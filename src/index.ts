import type { Catalog } from '@opencode-ai/models';
import { Agent } from '@opencode/plugin/effect';
import type { Plugin as V2 } from '@opencode/plugin/effect';
import { Data, Cause, Duration, Effect, Exit, Match, Option, Schema, Stream } from 'effect';
import type { Scope } from 'effect';
import { compact as compactArray } from 'es-toolkit';

import { compact } from './compact';
import { openCodeError, withOperationTimeout } from './errors';
import type { OpenCodeError } from './errors';
import { evaluateWithModel, selectEvaluator, verdictFromEval } from './evaluate';
import type { EvalResult, GenerateText } from './evaluate';
import {
  buildRoutingInstruction,
  classifyParentModel,
  INSTRUCTION_KEY,
  ParentChoiceKind,
  sameModelRef,
} from './instructions';
import { loadLiveModelMetadata, loadModelMetadata } from './models-dev';
import { createCircuitBreaker, isTransientProviderError } from './routing/circuit-breaker';
import type { CircuitBreaker } from './routing/circuit-breaker';
import { resolveModelIdentity } from './routing/identity';
import { formatModelRef, resolveFastDecision } from './routing/resolve-fast';
import type { FastResolution, ModelRef, ResolutionDetails } from './routing/resolve-fast';
import type { EnabledModel } from './routing/types';
import { catalogFromModels, parseOptions } from './runtime';
import type { CatalogModel, RouterOptions } from './runtime';
import { isT3DelegateTool, readT3Delegation } from './t3';
import { defaultTelemetryDbPath, FinishReasonSchema } from './telemetry/db';
import type { ChosenTier, DecisionSource } from './telemetry/db';
import { noopTelemetryTracker, openTelemetryTracker, toInterruptReason } from './telemetry/tracker';
import type { ChildSessionEvent, EscalationMatch, SettledRunNotice } from './telemetry/tracker';
import { createEmbedderHandle } from './telemetry/vectors';

const ID = 'opencode-subagent-router';
const SERVICE = 'subagent-router';

type SessionID = Parameters<V2.Context['session']['get']>[0]['sessionID'];

type LogExtra = {
  readonly error?: string;
  readonly parent?: ModelRef;
  readonly reason?: FastResolution['reason'];
  readonly evaluation?: EvalResult;
  readonly evaluator?: ModelRef;
  readonly fast?: ModelRef;
  readonly routing?: ResolutionDetails & {
    readonly reason: FastResolution['reason'];
    readonly rungs: ReadonlyArray<ModelRef>;
    readonly rung?: number;
  };
  readonly escalation?: EscalationMatch & {
    readonly from: string;
    readonly to: string;
  };
  readonly circuitBreaker?: {
    readonly from: string;
    readonly to: string;
    readonly cooldownUntil: number;
  };
  readonly incoming?: unknown;
};

type Log = (level: 'debug' | 'info' | 'warn' | 'error', message: string, extra?: LogExtra) => Effect.Effect<void>;

export type RouterDependencies = {
  readonly evaluate: typeof evaluateWithModel;
  readonly loadModelMetadata: typeof loadModelMetadata;
  readonly loadLiveModelMetadata: typeof loadLiveModelMetadata;
  readonly createEmbedder: typeof createEmbedderHandle;
  readonly now: () => number;
};

function withDefaults(overrides: Partial<RouterDependencies>): RouterDependencies {
  return {
    evaluate: overrides.evaluate ?? evaluateWithModel,
    loadModelMetadata: overrides.loadModelMetadata ?? loadModelMetadata,
    loadLiveModelMetadata: overrides.loadLiveModelMetadata ?? loadLiveModelMetadata,
    createEmbedder: overrides.createEmbedder ?? createEmbedderHandle,
    now: overrides.now ?? Date.now,
  };
}

function toModelRef(model: {
  readonly providerID: string;
  readonly id: string;
  readonly variant?: string | undefined;
}): ModelRef {
  return compact({ providerID: model.providerID, modelID: model.id, variant: model.variant });
}

const decodeSessionDeleted = Schema.decodeUnknownOption(
  Schema.Struct({
    type: Schema.Literal('session.deleted'),
    data: Schema.Struct({
      sessionID: Schema.String,
    }),
  }),
);

const decodeSessionCreated = Schema.decodeUnknownOption(
  Schema.Struct({
    type: Schema.Literal('session.created'),
    data: Schema.Struct({
      sessionID: Schema.String,
      parentID: Schema.optionalKey(Schema.String),
    }),
  }),
);

const decodeToolProgress = Schema.decodeUnknownOption(
  Schema.Struct({
    type: Schema.Literal('session.tool.progress'),
    data: Schema.Struct({
      id: Schema.String,
      metadata: Schema.Unknown,
    }),
  }),
);

const decodeAgentModel = Schema.decodeUnknownOption(
  Schema.Struct({
    providerID: Schema.String,
    id: Schema.String,
    variant: Schema.optionalKey(Schema.String),
  }),
);

const StepTokensPayloadSchema = Schema.Struct({
  input: Schema.Finite,
  output: Schema.Finite,
  reasoning: Schema.Finite,
  cache: Schema.Struct({
    read: Schema.Finite,
    write: Schema.Finite,
  }),
});

const ExecutionErrorPayloadSchema = Schema.Struct({
  status: Schema.optionalKey(Schema.Int),
  retryAfterMs: Schema.optionalKey(Schema.Int),
});

const decodeChildSessionEvent = Schema.decodeUnknownOption(
  Schema.Struct({
    type: Schema.Literals([
      'session.step.started',
      'session.step.first-token',
      'session.step.ended',
      'session.tool.failed',
      'session.execution.succeeded',
      'session.execution.failed',
      'session.execution.interrupted',
    ]),
    data: Schema.Struct({
      sessionID: Schema.String,
      reason: Schema.optionalKey(Schema.String),
      tokens: Schema.optionalKey(StepTokensPayloadSchema),
      cost: Schema.optionalKey(Schema.Finite),
      finish: Schema.optionalKey(FinishReasonSchema),
      files: Schema.optionalKey(Schema.Array(Schema.String)),
      error: Schema.optionalKey(ExecutionErrorPayloadSchema),
    }),
  }),
);

type StepUpReason = Data.TaggedEnum<{
  readonly History: { readonly escalation: EscalationMatch };
  readonly CircuitBreaker: { readonly cooldownUntil: number };
}>;

const StepUpReason = Data.taggedEnum<StepUpReason>();

const decodeChildSessionMetadata = Schema.decodeUnknownOption(
  Schema.Struct({
    sessionID: Schema.optionalKey(Schema.String),
    sessionId: Schema.optionalKey(Schema.String),
    childSessionID: Schema.optionalKey(Schema.String),
    childSessionId: Schema.optionalKey(Schema.String),
    status: Schema.optionalKey(Schema.String),
  }),
);

function extractChildMetadata(metadata: unknown) {
  const parsed = Option.getOrUndefined(decodeChildSessionMetadata(metadata));
  if (!parsed) {
    return { childSession: undefined, childRunning: false };
  }

  return {
    childSession: compactArray([parsed.sessionID, parsed.sessionId, parsed.childSessionID, parsed.childSessionId]).at(
      0,
    ),
    childRunning: parsed.status === 'running',
  };
}

function shouldRetryWithLiveMetadata(resolution: FastResolution): boolean {
  if (resolution.reason === 'same_generation_cheaper') {
    return false;
  }
  const reason = resolution.details?.crossModel;
  return (
    reason === 'parent_unresolved' ||
    reason === 'no_eligible_candidate' ||
    reason === 'no_unique_cheapest' ||
    reason === 'incomparable_candidates'
  );
}

function acceptsLiveRetry(original: FastResolution, retried: FastResolution): boolean {
  if (retried.details?.crossModel === 'parent_unresolved') {
    return false;
  }
  return original.details?.crossModel === 'parent_unresolved' || retried.reason === 'same_generation_cheaper';
}

function makeRouter(
  dependencies: RouterDependencies,
  options: RouterOptions,
  log: Log,
  catalogLoad: Effect.Effect<ReadonlyArray<EnabledModel>, OpenCodeError>,
  generateText: GenerateText,
  breaker: CircuitBreaker,
) {
  const [cachedCatalog, invalidateCatalog] = Effect.runSync(
    Effect.cachedInvalidateWithTTL(withOperationTimeout(catalogLoad, 'catalog_load', options.timeoutMs), (exit) =>
      Exit.isSuccess(exit) ? Duration.infinity : 0,
    ),
  );
  const getCatalog = cachedCatalog.pipe(
    Effect.catchCause((cause) =>
      log('warn', 'catalog_load_failed', { error: Cause.pretty(cause) }).pipe(Effect.as(undefined)),
    ),
  );

  const [cachedMetadata, invalidateMetadata] = Effect.runSync(
    Effect.cachedInvalidateWithTTL(
      Effect.suspend(() => dependencies.loadModelMetadata()),
      (exit) => (Exit.isSuccess(exit) ? Duration.infinity : 0),
    ),
  );
  const getModelMetadata = cachedMetadata.pipe(
    Effect.catchCause((cause) =>
      log('warn', 'model_metadata_load_failed', { error: Cause.pretty(cause) }).pipe(Effect.as(undefined)),
    ),
  );

  const [cachedLiveMetadata, invalidateLiveMetadata] = Effect.runSync(
    Effect.cachedInvalidateWithTTL(
      Effect.suspend(() => dependencies.loadLiveModelMetadata()),
      Duration.minutes(5),
    ),
  );
  const getLiveMetadata = cachedLiveMetadata.pipe(
    Effect.catchCause((cause) =>
      log('warn', 'live_model_metadata_load_failed', { error: Cause.pretty(cause) }).pipe(Effect.as(undefined)),
    ),
  );

  const invalidate = Effect.all([invalidateCatalog, invalidateMetadata, invalidateLiveMetadata], { discard: true });

  const resolveWith = (
    parent: ModelRef,
    catalog: ReadonlyArray<EnabledModel> | undefined,
    modelsDev: Catalog | undefined,
  ) => resolveFastDecision(parent, catalog ?? [], compact({ routes: options.routes, modelsDev }));

  const resolve = (parent: ModelRef) =>
    Effect.gen(function* () {
      const [catalog, modelsDev] = yield* Effect.all([getCatalog, getModelMetadata], { concurrency: 2 });
      const resolution = resolveWith(parent, catalog, modelsDev);
      if (!shouldRetryWithLiveMetadata(resolution)) {
        return { catalog, modelsDev, resolution };
      }

      // OpenCode's models.json cache is not refreshed reliably and can predate the parent or a cheaper sibling.
      const live = yield* getLiveMetadata;
      const retried = live === undefined ? undefined : resolveWith(parent, catalog, live);
      if (retried === undefined || !acceptsLiveRetry(resolution, retried)) {
        return { catalog, modelsDev, resolution };
      }

      yield* log('debug', 'model_metadata_live_fallback', { parent, reason: retried.reason });
      return { catalog, modelsDev: live, resolution: retried };
    });

  const route = (
    parent: ModelRef,
    task: { readonly agent?: string | undefined; readonly prompt: string },
    resolution: FastResolution,
  ) =>
    Effect.gen(function* () {
      const { ladder, rungs } = resolution;
      const [cheapest] = ladder;
      if (!cheapest) {
        yield* log('debug', 'no_fast_target', { parent, reason: resolution.reason });
        return undefined;
      }

      const healthy = ladder.filter((rung) => !breaker.isOpen(rung.ref));
      const evaluator = selectEvaluator(options.evaluator, healthy.length > 0 ? healthy : ladder);
      if (!evaluator) {
        yield* log('info', 'evaluator_disabled', { parent });
        return undefined;
      }

      const evaluation = yield* dependencies.evaluate(generateText, {
        evaluator,
        parent,
        ladder,
        task,
        timeoutMs: options.timeoutMs,
      });

      const verdict = verdictFromEval(evaluation, ladder, options.confidenceMin);
      const fast = verdict.action === 'downgrade' ? verdict.rung.ref : cheapest.ref;

      const routing: NonNullable<LogExtra['routing']> =
        verdict.action === 'downgrade'
          ? { reason: resolution.reason, rungs, rung: verdict.index, ...resolution.details }
          : { reason: resolution.reason, rungs, ...resolution.details };
      yield* log('info', verdict.reason, {
        evaluation,
        evaluator,
        fast,
        parent,
        routing,
      });

      return { fast, verdict };
    });

  return { resolve, route, invalidate };
}

type SubagentInput = {
  agent: Agent.ID;
  prompt: string;
  model?: string;
  sessionID?: string;
};

const isAgentID = Schema.is(Agent.ID);

function isSubagentInput(value: unknown): value is SubagentInput {
  return (
    typeof value === 'object' &&
    value !== null &&
    'agent' in value &&
    isAgentID(value.agent) &&
    'prompt' in value &&
    typeof value.prompt === 'string' &&
    (!('model' in value) || value.model === undefined || typeof value.model === 'string') &&
    (!('sessionID' in value) || value.sessionID === undefined || typeof value.sessionID === 'string')
  );
}

const LOGGERS = {
  debug: Effect.logDebug,
  info: Effect.logInfo,
  warn: Effect.logWarning,
  error: Effect.logError,
} as const;

/** Runs on the host's Effect runtime, so these land in OpenCode's server log. */
const hostLog: Log = (level, message, extra) =>
  LOGGERS[level](message).pipe(
    Effect.annotateLogs(
      extra === undefined ? { service: SERVICE } : { service: SERVICE, extra: JSON.stringify(extra) },
    ),
  );

const hostRequest = <A>(operation: string, request: Effect.Effect<A, unknown>): Effect.Effect<A, OpenCodeError> =>
  request.pipe(Effect.mapError((cause) => openCodeError(operation, cause)));

export type RouterHostContext = {
  readonly options: V2.Context['options'];
  readonly model: {
    readonly list: () => Effect.Effect<{ readonly data: ReadonlyArray<CatalogModel> }, unknown>;
  };
  readonly session: {
    readonly get: (input: { readonly sessionID: SessionID }) => Effect.Effect<
      {
        readonly parentID?: string | undefined;
        readonly model?:
          | { readonly providerID: string; readonly id: string; readonly variant?: string | undefined }
          | undefined;
      },
      unknown
    >;
    readonly instructions: {
      readonly entry: {
        readonly put: (input: {
          readonly sessionID: SessionID;
          readonly key: string;
          readonly value: string;
        }) => Effect.Effect<void, unknown>;
        readonly remove: (input: {
          readonly sessionID: SessionID;
          readonly key: string;
        }) => Effect.Effect<void, unknown>;
      };
    };
    readonly hook: (
      name: 'prompt',
      callback: (event: { readonly sessionID: SessionID }) => Effect.Effect<void>,
    ) => Effect.Effect<unknown, never, Scope.Scope>;
  };
  readonly agent: {
    readonly get: (input: {
      readonly agentID: Agent.ID;
    }) => Effect.Effect<{ readonly data: { readonly model?: unknown } }, unknown>;
  };
  readonly event: {
    readonly subscribe: (input?: {
      readonly types?: ReadonlyArray<
        | 'model.updated'
        | 'models-dev.refreshed'
        | 'session.deleted'
        | 'session.created'
        | 'session.tool.progress'
        | 'session.step.started'
        | 'session.step.first-token'
        | 'session.step.ended'
        | 'session.tool.failed'
        | 'session.execution.succeeded'
        | 'session.execution.failed'
        | 'session.execution.interrupted'
      >;
    }) => Stream.Stream<unknown, unknown>;
  };
  readonly experimental: {
    readonly generate: {
      readonly text: GenerateText;
    };
  };
  readonly tool: {
    readonly hook: {
      (
        name: 'execute.before',
        callback: (event: {
          readonly id: string;
          readonly tool: string;
          readonly sessionID: SessionID;
          readonly input: unknown;
        }) => Effect.Effect<void>,
      ): Effect.Effect<unknown, never, Scope.Scope>;
      (
        name: 'execute.after',
        callback: (
          event: {
            readonly id: string;
            readonly tool: string;
            readonly sessionID: SessionID;
            readonly input: unknown;
          } & (
            | {
                readonly status: 'completed';
                readonly result: { readonly metadata?: unknown };
              }
            | { readonly status: 'error'; readonly error: unknown }
          ),
        ) => Effect.Effect<void>,
      ): Effect.Effect<unknown, never, Scope.Scope>;
    };
  };
};

export function attachRouter(
  overrides: Partial<RouterDependencies>,
  ctx: RouterHostContext,
): Effect.Effect<void, never, Scope.Scope> {
  const dependencies = withDefaults(overrides);

  return Effect.gen(function* () {
    const options = parseOptions(ctx.options);
    const breaker = createCircuitBreaker(dependencies.now);
    const { resolve, route, invalidate } = makeRouter(
      dependencies,
      options,
      hostLog,
      hostRequest(
        'model.list',
        Effect.suspend(() => ctx.model.list()),
      ).pipe(Effect.map((response) => catalogFromModels(response.data))),
      ctx.experimental.generate.text,
      breaker,
    );

    const onSettled = (notice: SettledRunNotice) => {
      if (notice.outcome === 'provider_error') {
        breaker.trip(notice.chosenModel, notice.retryAfterMs);
      } else if (notice.outcome === 'ok') {
        breaker.recordSuccess(notice.chosenModel);
      }
    };

    const trackerOptions = {
      onSettled,
      ...Match.value(options.vectors.enabled).pipe(
        Match.when(true, () => ({
          createEmbedder: () =>
            dependencies.createEmbedder(options.vectors, {
              onError: (cause) => hostLog('warn', 'embedder_load_failed', { error: Cause.pretty(cause) }),
            }),
        })),
        Match.when(false, () => ({})),
        Match.exhaustive,
      ),
    };

    const tracker = yield* Match.value(options.telemetry).pipe(
      Match.when(true, () =>
        openTelemetryTracker(options.telemetryPath ?? defaultTelemetryDbPath(), dependencies.now, trackerOptions).pipe(
          Effect.catchCause((cause) =>
            hostLog('warn', 'telemetry_init_failed', { error: Cause.pretty(cause) }).pipe(
              Effect.as(noopTelemetryTracker),
            ),
          ),
        ),
      ),
      Match.when(false, () => Effect.succeed(noopTelemetryTracker)),
      Match.exhaustive,
    );

    // Pin each root session's routing instructions per parent model to avoid mid-session KV prefix cache invalidation.
    const syncedInstructions = new Map<string, { readonly parent: string; readonly instruction: string | null }>();

    const syncSessionInstructions = (sessionID: SessionID) =>
      Effect.gen(function* () {
        if (options.mode === 'classifier') {
          return;
        }

        const session = yield* hostRequest('session.get', ctx.session.get({ sessionID }));
        if (session.parentID || !session.model) {
          return;
        }

        const parent = toModelRef(session.model);
        const parentKey = formatModelRef(parent);
        const existing = syncedInstructions.get(sessionID);
        if (existing?.parent === parentKey) {
          return;
        }

        const { resolution } = yield* resolve(parent);
        const next = resolution.ladder.length > 0 ? buildRoutingInstruction(parent, resolution.ladder) : null;

        if (existing === undefined || existing.instruction !== next) {
          if (next === null) {
            yield* hostRequest(
              'session.instructions.remove',
              ctx.session.instructions.entry.remove({ sessionID, key: INSTRUCTION_KEY }),
            );
          } else {
            yield* hostRequest(
              'session.instructions.put',
              ctx.session.instructions.entry.put({ sessionID, key: INSTRUCTION_KEY, value: next }),
            );
          }
        }
        syncedInstructions.set(sessionID, { parent: parentKey, instruction: next });
      }).pipe(Effect.catchCause((cause) => hostLog('warn', 'instruction_sync_failed', { error: Cause.pretty(cause) })));

    yield* ctx.session.hook('prompt', (event) => syncSessionInstructions(event.sessionID));

    yield* ctx.event
      .subscribe({
        types: [
          'model.updated',
          'models-dev.refreshed',
          'session.deleted',
          'session.created',
          'session.tool.progress',
          'session.step.started',
          'session.step.first-token',
          'session.step.ended',
          'session.tool.failed',
          'session.execution.succeeded',
          'session.execution.failed',
          'session.execution.interrupted',
        ],
      })
      .pipe(
        Stream.runForEach((event) => {
          const deleted = Option.getOrUndefined(decodeSessionDeleted(event));
          if (deleted) {
            syncedInstructions.delete(deleted.data.sessionID);
            return tracker.forgetChildSession(deleted.data.sessionID);
          }

          const created = Option.getOrUndefined(decodeSessionCreated(event));
          if (created) {
            if (created.data.parentID) {
              return tracker.trackChildSession({
                childSession: created.data.sessionID,
                parentSession: created.data.parentID,
              });
            }
            return Effect.void;
          }

          const progress = Option.getOrUndefined(decodeToolProgress(event));
          if (progress) {
            const { childSession } = extractChildMetadata(progress.data.metadata);
            if (childSession) {
              return tracker.bindChildSession({ id: progress.data.id, childSession });
            }
            return Effect.void;
          }

          const childEvent = Option.getOrUndefined(decodeChildSessionEvent(event));
          if (childEvent) {
            const { sessionID, reason, tokens, cost, finish, files, error } = childEvent.data;
            return tracker.recordChildEvent(
              Match.value(childEvent.type).pipe(
                Match.withReturnType<ChildSessionEvent>(),
                Match.when('session.step.ended', () =>
                  compact({
                    type: 'session.step.ended' as const,
                    childSession: sessionID,
                    tokens: tokens
                      ? {
                          input: tokens.input,
                          output: tokens.output,
                          reasoning: tokens.reasoning,
                          cacheRead: tokens.cache.read,
                          cacheWrite: tokens.cache.write,
                        }
                      : undefined,
                    costUsd: cost,
                    finish,
                    files,
                  }),
                ),
                Match.when('session.execution.failed', () =>
                  compact({
                    type: 'session.execution.failed' as const,
                    childSession: sessionID,
                    transient: isTransientProviderError(error),
                    retryAfterMs: error?.retryAfterMs,
                  }),
                ),
                Match.when('session.execution.interrupted', () => ({
                  type: 'session.execution.interrupted',
                  childSession: sessionID,
                  reason: toInterruptReason(reason),
                })),
                Match.orElse((type) => ({ type, childSession: sessionID })),
              ),
            );
          }

          return invalidate;
        }),
        Effect.catchCause((cause) => hostLog('warn', 'event_subscribe_failed', { error: Cause.pretty(cause) })),
        Effect.forkScoped,
      );

    yield* ctx.tool.hook('execute.before', (event) => {
      const isT3 = isT3DelegateTool(event.tool);
      if (event.tool !== 'subagent' && !isT3) {
        return Effect.void;
      }

      const input = isSubagentInput(event.input) ? event.input : undefined;

      return Effect.gen(function* () {
        const t3 = isT3 ? readT3Delegation(event.input) : undefined;
        if (t3 && 'skip' in t3) {
          yield* hostLog(t3.level, t3.skip);
          return;
        }

        const target = t3 ? { kind: 't3' as const, t3 } : input ? { kind: 'native' as const, input } : undefined;
        if (!target) {
          return;
        }

        if (target.kind === 'native' && target.input.sessionID !== undefined) {
          yield* hostLog('debug', 'follow_up');
          return;
        }

        const caller = yield* hostRequest('session.get', ctx.session.get({ sessionID: event.sessionID }));
        if (caller.parentID) {
          yield* hostLog('debug', 'not_primary_child');
          return;
        }

        if (!caller.model) {
          yield* hostLog('warn', 'parent_model_unavailable');
          return;
        }

        const parent = toModelRef(caller.model);
        const rawModel = target.kind === 't3' ? target.t3.model : target.input.model;

        if (target.kind === 'native' && rawModel === undefined) {
          const agent = yield* hostRequest('agent.get', ctx.agent.get({ agentID: target.input.agent }));
          if (agent.data.model) {
            yield* hostLog('info', 'pinned_model', { incoming: agent.data.model });
            return;
          }
        }

        const { catalog, modelsDev, resolution } = yield* resolve(parent);
        const choice = classifyParentModel(rawModel, parent, resolution.ladder, catalog);
        const task = target.kind === 't3' ? target.t3.task : { agent: target.input.agent, prompt: target.input.prompt };
        const parentModel = formatModelRef(parent);
        const identityOf = (ref: ModelRef) => resolveModelIdentity(ref, catalog, modelsDev);
        const recordRun = (chosenRef: ModelRef, chosenTier: ChosenTier, decisionSource: DecisionSource) => {
          const identity = identityOf(chosenRef);
          return tracker.recordStart({
            id: event.id,
            parentSession: event.sessionID,
            transport: target.kind,
            agent: task.agent,
            parentModel,
            chosenModel: formatModelRef(chosenRef),
            canonicalModel: identity.canonical,
            qualifiedModel: identity.qualified,
            canonicalResolved: identity.resolved,
            chosenTier,
            decisionSource,
            prompt: task.prompt,
          });
        };

        const applyStepUp = (
          chosenIndex: number,
          chosenModel: string,
          fromParentChoice: boolean,
          stepUp: StepUpReason,
        ) => {
          const decisionSource: DecisionSource = Match.value(stepUp).pipe(
            Match.tagsExhaustive({
              History: () => 'escalated' as const,
              CircuitBreaker: () => 'circuit_breaker' as const,
            }),
          );
          const logStepUp = (to: string, fast?: ModelRef) =>
            Match.value(stepUp).pipe(
              Match.tagsExhaustive({
                History: ({ escalation }) =>
                  hostLog(
                    'info',
                    'history_escalated',
                    compact({ parent, fast, escalation: { from: chosenModel, to, ...escalation } }),
                  ),
                CircuitBreaker: ({ cooldownUntil }) =>
                  hostLog(
                    'info',
                    'circuit_breaker_step_up',
                    compact({ parent, fast, circuitBreaker: { from: chosenModel, to, cooldownUntil } }),
                  ),
              }),
            );

          return Match.value(breaker.selectHealthyStepUp(parent, resolution.ladder, chosenIndex)).pipe(
            Match.tagsExhaustive({
              Rung: ({ rung }) =>
                Effect.gen(function* () {
                  const steppedModel = formatModelRef(rung.ref);
                  if (target.kind === 'native') {
                    target.input.model = steppedModel;
                    yield* logStepUp(steppedModel, rung.ref);
                    yield* recordRun(rung.ref, rung.tier, decisionSource);
                    return;
                  }

                  const skipped = target.t3.apply(rung.ref, parent);
                  if (skipped) {
                    if (fromParentChoice) {
                      target.t3.stripModel();
                    }
                    yield* hostLog(skipped.level, skipped.skip);
                    yield* recordRun(parent, 'parent', 'fallback_keep');
                    return;
                  }

                  yield* logStepUp(steppedModel, rung.ref);
                  yield* recordRun(rung.ref, rung.tier, decisionSource);
                }),
              Parent: ({ ref }) =>
                Effect.gen(function* () {
                  const steppedModel = formatModelRef(ref);
                  if (fromParentChoice) {
                    if (target.kind === 'native') {
                      target.input.model = steppedModel;
                    } else {
                      target.t3.stripModel();
                    }
                  }
                  yield* logStepUp(steppedModel);
                  yield* recordRun(ref, 'parent', decisionSource);
                }),
            }),
          );
        };

        switch (choice.kind) {
          case ParentChoiceKind.keptParent:
            yield* hostLog('info', 'parent_kept', { parent, incoming: rawModel });
            yield* recordRun(choice.ref, 'parent', 'parent');
            return;
          case ParentChoiceKind.downgraded: {
            const chosenModel = formatModelRef(choice.rung.ref);
            const chosenIndex = resolution.ladder.indexOf(choice.rung);
            const cooldownUntil = breaker.cooldownUntil(choice.rung.ref);
            if (cooldownUntil !== undefined) {
              yield* applyStepUp(chosenIndex, chosenModel, true, StepUpReason.CircuitBreaker({ cooldownUntil }));
              return;
            }
            const chosenIdentity = identityOf(choice.rung.ref);
            const escalation = yield* tracker.checkEscalation({
              chosenModel: chosenIdentity.canonical,
              qualifiedModel: chosenIdentity.qualified,
              canonicalResolved: chosenIdentity.resolved,
              agent: task.agent,
              prompt: task.prompt,
            });
            if (escalation) {
              yield* applyStepUp(chosenIndex, chosenModel, true, StepUpReason.History({ escalation }));
              return;
            }
            yield* hostLog('info', 'parent_downgraded', {
              parent,
              fast: choice.rung.ref,
              incoming: rawModel,
              routing: {
                reason: resolution.reason,
                rungs: resolution.rungs,
                rung: chosenIndex,
                ...resolution.details,
              },
            });
            yield* recordRun(choice.rung.ref, choice.rung.tier, 'parent');
            return;
          }
          case ParentChoiceKind.pinned:
            yield* hostLog('info', 'pinned_model', { parent, incoming: rawModel });
            return;
          case ParentChoiceKind.invalid: {
            let fallbackRef = parent;
            let fallbackTier: ChosenTier = 'parent';
            if (target.kind === 'native') {
              delete target.input.model;
              const agent = yield* hostRequest('agent.get', ctx.agent.get({ agentID: target.input.agent })).pipe(
                Effect.catchCause(() => Effect.succeed(undefined)),
              );
              const configured = Option.getOrUndefined(decodeAgentModel(agent?.data.model));
              if (configured) {
                fallbackRef = toModelRef(configured);
                fallbackTier = resolution.ladder.find((rung) => sameModelRef(rung.ref, fallbackRef))?.tier ?? 'parent';
              }
            } else {
              target.t3.stripModel();
            }
            yield* hostLog('warn', 'invalid_parent_model', { parent, incoming: choice.raw });
            yield* recordRun(fallbackRef, fallbackTier, 'fallback_keep');
            return;
          }
          case ParentChoiceKind.omitted:
            break;
        }

        if (options.mode === 'parent') {
          yield* hostLog('info', 'parent_omitted', { parent });
          yield* recordRun(parent, 'parent', 'fallback_keep');
          return;
        }

        const routed = yield* route(parent, task, resolution);
        if (routed?.verdict.action !== 'downgrade') {
          yield* recordRun(parent, 'parent', routed ? 'evaluator' : 'fallback_keep');
          return;
        }

        const { fast } = routed;
        const fastModel = formatModelRef(fast);
        const cooldownUntil = breaker.cooldownUntil(fast);
        if (cooldownUntil !== undefined) {
          yield* applyStepUp(routed.verdict.index, fastModel, false, StepUpReason.CircuitBreaker({ cooldownUntil }));
          return;
        }
        const fastIdentity = identityOf(fast);
        const escalation = yield* tracker.checkEscalation({
          chosenModel: fastIdentity.canonical,
          qualifiedModel: fastIdentity.qualified,
          canonicalResolved: fastIdentity.resolved,
          agent: task.agent,
          prompt: task.prompt,
        });
        if (escalation) {
          yield* applyStepUp(routed.verdict.index, fastModel, false, StepUpReason.History({ escalation }));
          return;
        }

        if (target.kind === 'native') {
          target.input.model = fastModel;
          yield* recordRun(fast, routed.verdict.rung.tier, 'evaluator');
          return;
        }

        const skipped = target.t3.apply(fast, parent);
        if (skipped) {
          yield* hostLog(skipped.level, skipped.skip);
          yield* recordRun(parent, 'parent', 'fallback_keep');
          return;
        }

        yield* recordRun(fast, routed.verdict.rung.tier, 'evaluator');
      }).pipe(
        Effect.catchCause((cause) => hostLog('warn', 'routing_failed', { error: Cause.pretty(cause) })),
        Effect.annotateLogs({ transport: isT3 ? 't3' : 'native' }),
      );
    });

    yield* ctx.tool.hook('execute.after', (event) => {
      if (event.tool !== 'subagent' && !isT3DelegateTool(event.tool)) {
        return Effect.void;
      }

      const meta =
        event.status === 'completed'
          ? extractChildMetadata(event.result.metadata)
          : { childSession: undefined, childRunning: false };
      return tracker.recordEnd({
        id: event.id,
        status: event.status,
        childSession: meta.childSession,
        childRunning: event.tool === 'subagent' && meta.childRunning,
      });
    });
  });
}

export function createPlugin(overrides: Partial<RouterDependencies> = {}): V2.Plugin {
  return {
    id: ID,
    effect: attachRouter.bind(undefined, overrides),
  };
}

export default createPlugin();

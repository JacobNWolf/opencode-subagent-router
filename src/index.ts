import { Agent } from '@opencode/plugin/effect';
import type { Plugin as V2 } from '@opencode/plugin/effect';
import { Cause, Duration, Effect, Exit, Option, Schema, Stream } from 'effect';
import type { Scope } from 'effect';

import { decide } from './decide';
import { openCodeError, withOperationTimeout } from './errors';
import type { OpenCodeError } from './errors';
import { askJev } from './jev';
import type { JevAnswers } from './jev';
import { loadModelMetadata } from './models-dev';
import { formatModelRef, resolveFastDecision } from './routing/resolve-fast';
import type { FastResolution, ModelRef, ResolutionDetails } from './routing/resolve-fast';
import type { EnabledModel } from './routing/types';
import { catalogFromModels, getOpenRouterApiKey, parseOptions } from './runtime';
import type { CatalogModel, RouterOptions } from './runtime';
import { isT3DelegateTool, readT3Delegation } from './t3';

const ID = 'opencode-subagent-router';
const SERVICE = 'jev-router';

type LogExtra = {
  readonly error?: string;
  readonly parent?: ModelRef;
  readonly reason?: FastResolution['reason'];
  readonly answers?: JevAnswers;
  readonly fast?: ModelRef;
  readonly routing?: ResolutionDetails & {
    readonly reason: FastResolution['reason'];
    readonly rungs: ReadonlyArray<ModelRef>;
    readonly rung?: number;
  };
  readonly incoming?: unknown;
};

type Log = (level: 'debug' | 'info' | 'warn' | 'error', message: string, extra?: LogExtra) => Effect.Effect<void>;

export type RouterDependencies = {
  readonly ask: typeof askJev;
  readonly apiKey: () => Effect.Effect<Option.Option<string>>;
  readonly loadModelMetadata: typeof loadModelMetadata;
};

function withDefaults(overrides: Partial<RouterDependencies>): RouterDependencies {
  return {
    ask: overrides.ask ?? askJev,
    apiKey: overrides.apiKey ?? getOpenRouterApiKey,

    loadModelMetadata: overrides.loadModelMetadata ?? loadModelMetadata,
  };
}

function makeRouter(
  dependencies: RouterDependencies,
  options: RouterOptions,
  log: Log,
  catalogLoad: Effect.Effect<ReadonlyArray<EnabledModel>, OpenCodeError>,
) {
  const [cachedCatalog, invalidateCatalog] = Effect.runSync(
    Effect.cachedInvalidateWithTTL(withOperationTimeout(catalogLoad, 'catalog_load', options.timeoutMs), (exit) =>
      Exit.isSuccess(exit) ? Duration.infinity : 0,
    ),
  );
  const getCatalog = cachedCatalog.pipe(
    Effect.catchCause((cause) =>
      log('warn', 'catalog_load_failed', { error: Cause.pretty(cause) }).pipe(
        Effect.map((): ReadonlyArray<EnabledModel> => []),
      ),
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

  const getApiKey = Effect.runSync(Effect.cached(dependencies.apiKey()));
  const invalidate = Effect.all([invalidateCatalog, invalidateMetadata], { discard: true });

  const route = (parent: ModelRef, task: { readonly agent?: string | undefined; readonly prompt: string }) =>
    Effect.gen(function* () {
      const [catalog, modelsDev] = yield* Effect.all([getCatalog, getModelMetadata], { concurrency: 2 });
      const resolution = resolveFastDecision(
        parent,
        catalog,
        modelsDev === undefined ? { routes: options.routes } : { routes: options.routes, modelsDev },
      );

      const { rungs } = resolution;
      const [cheapest] = rungs;
      if (!cheapest) {
        yield* log('debug', 'no_fast_target', { parent, reason: resolution.reason });
        return undefined;
      }

      const apiKey = yield* getApiKey;
      if (Option.isNone(apiKey)) {
        yield* log('warn', 'missing_openrouter_api_key');
        return undefined;
      }

      const answers = yield* dependencies.ask({
        apiKey: apiKey.value,
        state: task.agent === undefined ? { prompt: task.prompt } : { subagent_type: task.agent, prompt: task.prompt },
        timeoutMs: options.timeoutMs,
      });

      const verdict = decide(answers, rungs.length, options.confidenceMin);
      const rung = verdict.action === 'downgrade' ? verdict.rung : 0;
      const fast = rungs[rung] ?? cheapest;

      const routing: NonNullable<LogExtra['routing']> =
        verdict.action === 'downgrade'
          ? { reason: resolution.reason, rungs, rung: verdict.rung, ...resolution.details }
          : { reason: resolution.reason, rungs, ...resolution.details };
      yield* log('info', verdict.reason, {
        answers,
        fast,
        parent,
        routing,
      });

      return { fast, verdict };
    });

  return { route, invalidate };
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
    readonly get: (input: {
      readonly sessionID: Parameters<V2.Context['session']['get']>[0]['sessionID'];
    }) => Effect.Effect<
      {
        readonly parentID?: string | undefined;
        readonly model?:
          | { readonly providerID: string; readonly id: string; readonly variant?: string | undefined }
          | undefined;
      },
      unknown
    >;
  };
  readonly agent: {
    readonly get: (input: {
      readonly agentID: Agent.ID;
    }) => Effect.Effect<{ readonly data: { readonly model?: unknown } }, unknown>;
  };
  readonly event: {
    readonly subscribe: (input?: {
      readonly types?: ReadonlyArray<'model.updated' | 'models-dev.refreshed'>;
    }) => Stream.Stream<unknown, unknown>;
  };
  readonly tool: {
    readonly hook: (
      name: 'execute.before',
      callback: (event: {
        readonly tool: string;
        readonly sessionID: Parameters<V2.Context['session']['get']>[0]['sessionID'];
        readonly input: unknown;
      }) => Effect.Effect<void>,
    ) => Effect.Effect<unknown, never, Scope.Scope>;
  };
};

export function attachRouter(
  overrides: Partial<RouterDependencies>,
  ctx: RouterHostContext,
): Effect.Effect<void, never, Scope.Scope> {
  const dependencies = withDefaults(overrides);

  return Effect.gen(function* () {
    const { route, invalidate } = makeRouter(
      dependencies,
      parseOptions(ctx.options),
      hostLog,
      hostRequest(
        'model.list',
        Effect.suspend(() => ctx.model.list()),
      ).pipe(Effect.map((response) => catalogFromModels(response.data))),
    );

    yield* ctx.event.subscribe({ types: ['model.updated', 'models-dev.refreshed'] }).pipe(
      Stream.runForEach(() => invalidate),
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

        if (target.kind === 'native') {
          if (target.input.sessionID !== undefined) {
            yield* hostLog('debug', 'follow_up');
            return;
          }

          if (target.input.model !== undefined) {
            yield* hostLog('info', 'pinned_model', { incoming: target.input.model });
            return;
          }
        }

        const caller = yield* hostRequest('session.get', ctx.session.get({ sessionID: event.sessionID }));
        if (caller.parentID) {
          yield* hostLog('debug', 'not_primary_child');
          return;
        }

        if (target.kind === 'native') {
          const agent = yield* hostRequest('agent.get', ctx.agent.get({ agentID: target.input.agent }));
          if (agent.data.model) {
            yield* hostLog('info', 'pinned_model', { incoming: agent.data.model });
            return;
          }
        }

        if (!caller.model) {
          yield* hostLog('warn', 'parent_model_unavailable');
          return;
        }

        const parent: ModelRef =
          caller.model.variant === undefined
            ? { providerID: caller.model.providerID, modelID: caller.model.id }
            : { providerID: caller.model.providerID, modelID: caller.model.id, variant: caller.model.variant };

        const task = target.kind === 't3' ? target.t3.task : { agent: target.input.agent, prompt: target.input.prompt };
        const routed = yield* route(parent, task);
        if (routed?.verdict.action !== 'downgrade') {
          return;
        }

        const { fast } = routed;
        if (target.kind === 'native') {
          target.input.model = formatModelRef(fast);
          return;
        }

        const skipped = target.t3.apply(fast, parent);
        if (skipped) {
          yield* hostLog(skipped.level, skipped.skip);
        }
      }).pipe(
        Effect.catchCause((cause) => hostLog('warn', 'routing_failed', { error: Cause.pretty(cause) })),
        Effect.annotateLogs({ transport: isT3 ? 't3' : 'native' }),
      );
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

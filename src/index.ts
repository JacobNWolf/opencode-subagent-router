import type { Agent, Plugin as V2 } from '@opencode/plugin/effect';
import { Cause, Effect, Option } from 'effect';

import { decide } from './decide';
import { openCodeError, withOperationTimeout, type OpenCodeError } from './errors';
import { askJev } from './jev';
import { loadModelMetadata } from './models-dev';
import { resolveFastDecision, type ModelRef } from './routing/resolve-fast';
import type { EnabledModel } from './routing/types';
import { catalogFromModels, getOpenRouterApiKey, parseOptions, type RouterOptions } from './runtime';
import { isT3DelegateTool, readT3Delegation } from './t3';

const ID = 'opencode-subagent-router';
const SERVICE = 'jev-router';

type Log = (
  level: 'debug' | 'info' | 'warn' | 'error',
  message: string,
  extra?: Readonly<Record<string, unknown>>,
) => Effect.Effect<void>;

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
  catalogLoad: Effect.Effect<readonly EnabledModel[], OpenCodeError>,
) {
  const getCatalog = Effect.runSync(
    Effect.cached(
      withOperationTimeout(catalogLoad, 'catalog_load', options.timeoutMs).pipe(
        Effect.catchCause((cause) =>
          log('warn', 'catalog_load_failed', { error: Cause.pretty(cause) }).pipe(
            Effect.map((): readonly EnabledModel[] => []),
          ),
        ),
      ),
    ),
  );
  const getModelMetadata = Effect.runSync(
    Effect.cached(
      dependencies
        .loadModelMetadata(options.timeoutMs)
        .pipe(
          Effect.catchCause((cause) =>
            log('warn', 'model_metadata_load_failed', { error: Cause.pretty(cause) }).pipe(Effect.as(undefined)),
          ),
        ),
    ),
  );
  const getApiKey = Effect.runSync(Effect.cached(dependencies.apiKey()));

  return (parent: ModelRef, task: { readonly agent?: string | undefined; readonly prompt: string }) =>
    Effect.gen(function* () {
      const [catalog, modelsDev] = yield* Effect.all([getCatalog, getModelMetadata], { concurrency: 2 });
      const resolution = resolveFastDecision(parent, catalog, {
        routes: options.routes,
        ...(modelsDev === undefined ? {} : { modelsDev }),
      });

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
        state: {
          ...(task.agent === undefined ? {} : { subagent_type: task.agent }),
          prompt: task.prompt,
        },
        timeoutMs: options.timeoutMs,
      });

      const verdict = decide(answers, rungs.length, options.confidenceMin);
      const rung = verdict.action === 'downgrade' ? verdict.rung : 0;
      const fast = rungs[rung] ?? cheapest;

      yield* log('info', verdict.reason, {
        answers,
        fast,
        parent,
        routing: {
          reason: resolution.reason,
          rungs,
          ...(verdict.action === 'downgrade' ? { rung: verdict.rung } : {}),
          ...resolution.details,
        },
      });

      return { fast, verdict };
    });
}

type SubagentInput = {
  agent: Agent.ID;
  prompt: string;
  model?: string;
  sessionID?: string;
};

const LOGGERS = {
  debug: Effect.logDebug,
  info: Effect.logInfo,
  warn: Effect.logWarning,
  error: Effect.logError,
} as const;

/** Runs on the host's Effect runtime, so these land in OpenCode's server log. */
const hostLog: Log = (level, message, extra) =>
  LOGGERS[level](message).pipe(
    Effect.annotateLogs({ service: SERVICE, ...(extra === undefined ? {} : { extra: JSON.stringify(extra) }) }),
  );

const hostRequest = <A>(operation: string, request: Effect.Effect<A, unknown>): Effect.Effect<A, OpenCodeError> =>
  request.pipe(Effect.mapError((cause) => openCodeError(operation, cause)));

export function createPlugin(overrides: Partial<RouterDependencies> = {}): V2.Plugin {
  const dependencies = withDefaults(overrides);

  return {
    id: ID,
    effect: (ctx) =>
      Effect.gen(function* () {
        const route = makeRouter(
          dependencies,
          parseOptions(ctx.options),
          hostLog,
          hostRequest('model.list', ctx.model.list()).pipe(Effect.map((response) => catalogFromModels(response.data))),
        );

        yield* ctx.tool.hook('execute.before', (event) => {
          const isT3 = isT3DelegateTool(event.tool);
          if (event.tool !== 'subagent' && !isT3) return Effect.void;

          const input = event.input as SubagentInput;

          return Effect.gen(function* () {
            const t3 = isT3 ? readT3Delegation(event.input) : undefined;
            if (t3 && 'skip' in t3) {
              yield* hostLog(t3.level, t3.skip);
              return;
            }

            if (!t3) {
              if (input.sessionID !== undefined) {
                yield* hostLog('debug', 'follow_up');
                return;
              }

              if (input.model !== undefined) {
                yield* hostLog('info', 'pinned_model', { incoming: input.model });
                return;
              }
            }

            const caller = yield* hostRequest('session.get', ctx.session.get({ sessionID: event.sessionID }));
            if (caller.parentID) {
              yield* hostLog('debug', 'not_primary_child');
              return;
            }

            if (!t3) {
              const agent = yield* hostRequest('agent.get', ctx.agent.get({ agentID: input.agent }));
              if (agent.data.model) {
                yield* hostLog('info', 'pinned_model', { incoming: agent.data.model });
                return;
              }
            }

            if (!caller.model) {
              yield* hostLog('warn', 'parent_model_unavailable');
              return;
            }

            const parent: ModelRef = {
              providerID: caller.model.providerID,
              modelID: caller.model.id,
              ...(caller.model.variant === undefined ? {} : { variant: caller.model.variant }),
            };

            const routed = yield* route(parent, t3?.task ?? { agent: input.agent, prompt: input.prompt });
            if (routed?.verdict.action !== 'downgrade') return;

            const { fast } = routed;
            if (!t3) {
              input.model = `${fast.providerID}/${fast.modelID}${fast.variant ? `#${fast.variant}` : ''}`;
              return;
            }

            const skipped = t3.apply(fast, parent);
            if (skipped) yield* hostLog(skipped.level, skipped.skip);
          }).pipe(
            Effect.catchCause((cause) => hostLog('warn', 'routing_failed', { error: Cause.pretty(cause) })),
            Effect.annotateLogs({ transport: isT3 ? 't3' : 'native' }),
          );
        });
      }),
  };
}

export default createPlugin();

import { expect } from 'bun:test';

import { Session } from '@opencode/schema/session';
import { Effect, Exit, Logger, References, Scope, Stream } from 'effect';

import { compact } from '../src/compact';
import type { EvalResult, GenerateText } from '../src/evaluate';
import { attachRouter, createPlugin } from '../src/index';
import type { RouterDependencies, RouterHostContext } from '../src/index';
import { modelMetadataLoadError } from '../src/models-dev';
import type { CatalogModel, RawRouterOptions } from '../src/runtime';

export const cheapEval: EvalResult = {
  kind: 'search',
  scope: 'single_file',
  reasoning: 'mechanical',
  edits: false,
  confidence: 1,
};

export const opus: CatalogModel = {
  id: 'opus',
  modelID: 'opus',
  providerID: 'claude-agent',
  name: 'Opus 5.5',
  capabilities: { tools: true, input: ['text'], output: ['text'] },
  limit: { context: 1_000_000, output: 0 },
  variants: [{ id: 'low' }, { id: 'high' }],
};

export const sonnet: CatalogModel = {
  id: 'sonnet',
  modelID: 'sonnet',
  providerID: 'claude-agent',
  name: 'Sonnet 5.5',
  capabilities: { tools: true, input: ['text'], output: ['text'] },
  limit: { context: 1_000_000, output: 0 },
  variants: [{ id: 'low' }, { id: 'high' }],
};

export type CallerSession = { parentID?: string; model?: { providerID: string; id: string; variant?: string } };

export type Setup = {
  caller?: CallerSession;
  getCaller?: (sessionID: string) => CallerSession;
  agentModel?: unknown;
  agentFails?: boolean;
  models?: ReadonlyArray<CatalogModel>;
  loadModels?: () => Effect.Effect<{ readonly data: ReadonlyArray<CatalogModel> }, unknown>;
  modelsFail?: boolean;
  metadataFails?: boolean;
  loadMetadata?: RouterDependencies['loadModelMetadata'];
  loadLiveMetadata?: RouterDependencies['loadLiveModelMetadata'];
  createEmbedder?: RouterDependencies['createEmbedder'];
  now?: RouterDependencies['now'];
  events?: Stream.Stream<unknown, unknown>;
  sessionFails?: boolean;
  instructionFails?: boolean;
  options?: RawRouterOptions;
  evaluation?: EvalResult;
  generateFails?: boolean;
  generateText?: GenerateText;
};

type BeforeHookCallback = (event: {
  readonly id: string;
  readonly tool: string;
  readonly sessionID: Session.ID;
  readonly input: unknown;
}) => Effect.Effect<void>;
type AfterHookCallback = (
  event: {
    readonly id: string;
    readonly tool: string;
    readonly sessionID: Session.ID;
    readonly input: unknown;
  } & (
    | {
        readonly status: 'completed';
        readonly result: { readonly metadata?: unknown };
      }
    | { readonly status: 'error'; readonly error: unknown }
  ),
) => Effect.Effect<void>;
type PromptHookCallback = Parameters<RouterHostContext['session']['hook']>[1];

export const parentCaller: CallerSession = { model: { providerID: 'claude-agent', id: 'opus', variant: 'high' } };

export async function setupPlugin(setup: Setup = {}) {
  const logs: Array<string> = [];
  const generated: Array<Parameters<GenerateText>[0]> = [];
  const agentLookups: Array<unknown> = [];
  const transports: Array<unknown> = [];
  const instructionPuts: Array<{ readonly sessionID: string; readonly key: string; readonly value: string }> = [];
  const instructionRemoves: Array<{ readonly sessionID: string; readonly key: string }> = [];
  let beforeHook!: BeforeHookCallback;
  let afterHook!: AfterHookCallback;
  let promptHook!: PromptHookCallback;
  let callSeq = 0;

  function toolHookImpl(name: 'execute.before', callback: BeforeHookCallback): Effect.Effect<unknown>;
  function toolHookImpl(name: 'execute.after', callback: AfterHookCallback): Effect.Effect<unknown>;
  function toolHookImpl(
    ...args: readonly ['execute.before', BeforeHookCallback] | readonly ['execute.after', AfterHookCallback]
  ): Effect.Effect<unknown> {
    return Effect.sync(() => {
      if (args[0] === 'execute.before') {
        beforeHook = args[1];
      } else {
        afterHook = args[1];
      }
      return { dispose: Effect.void };
    });
  }

  const ctx: RouterHostContext = {
    options: { telemetryPath: ':memory:', ...setup.options },
    model: {
      list: () => {
        if (setup.loadModels) {
          return setup.loadModels();
        }
        return setup.modelsFail
          ? Effect.fail(new Error('models unavailable'))
          : Effect.succeed({ data: setup.models ?? [opus] });
      },
    },
    session: {
      get: ({ sessionID }) =>
        setup.sessionFails
          ? Effect.fail(new Error('session unavailable'))
          : Effect.succeed(setup.getCaller ? setup.getCaller(sessionID) : (setup.caller ?? parentCaller)),
      instructions: {
        entry: {
          put: (input) => {
            if (setup.instructionFails) {
              return Effect.fail(new Error('instructions unavailable'));
            }
            instructionPuts.push(input);
            return Effect.void;
          },
          remove: (input) => {
            if (setup.instructionFails) {
              return Effect.fail(new Error('instructions unavailable'));
            }
            instructionRemoves.push(input);
            return Effect.void;
          },
        },
      },
      hook: (name, callback) =>
        Effect.sync(() => {
          expect(name).toBe('prompt');
          promptHook = callback;
          return { dispose: Effect.void };
        }),
    },
    agent: {
      get: (input) => {
        agentLookups.push(input);
        if (setup.agentFails) {
          return Effect.fail(new Error('agent unavailable'));
        }

        return Effect.succeed({ data: setup.agentModel === undefined ? {} : { model: setup.agentModel } });
      },
    },
    event: {
      subscribe: () => setup.events ?? Stream.empty,
    },
    experimental: {
      generate: {
        text: (input) => {
          generated.push(input);
          if (setup.generateText) {
            return setup.generateText(input);
          }
          if (setup.generateFails) {
            return Effect.fail(new Error('evaluator unavailable'));
          }
          return Effect.succeed({ text: JSON.stringify(setup.evaluation ?? cheapEval) });
        },
      },
    },
    tool: {
      hook: toolHookImpl,
    },
  };

  const dependencies: Partial<RouterDependencies> = compact({
    loadModelMetadata:
      setup.loadMetadata ??
      (() =>
        setup.metadataFails
          ? Effect.fail(modelMetadataLoadError(new Error('metadata unavailable')))
          : Effect.succeed({ providers: {}, models: {} })),
    loadLiveModelMetadata:
      setup.loadLiveMetadata ?? (() => Effect.fail(modelMetadataLoadError(new Error('live metadata disabled')))),
    createEmbedder: setup.createEmbedder,
    now: setup.now,
  });

  expect(createPlugin(dependencies).id).toBe('opencode-subagent-router');
  const scope = Effect.runSync(Scope.make());
  const logger = Logger.make(({ message, fiber }) => {
    logs.push(String(Array.isArray(message) ? message[0] : message));
    transports.push(fiber.getRef(References.CurrentLogAnnotations).transport);
  });

  await Effect.runPromise(
    attachRouter(dependencies, ctx).pipe(
      Scope.provide(scope),
      Effect.provide(Logger.layer([logger])),
      Effect.provideService(References.MinimumLogLevel, 'Debug'),
    ),
  );

  const run = async <T extends object>(
    tool: string,
    input: T,
    sessionID = 'ses_parent',
    id = `call_${++callSeq}`,
  ): Promise<T> => {
    await Effect.runPromise(
      beforeHook({ id, tool, sessionID: Session.ID.make(sessionID), input }).pipe(
        Effect.provide(Logger.layer([logger])),
        Effect.provideService(References.MinimumLogLevel, 'Debug'),
      ),
    );

    return input;
  };

  const after = async (
    event: {
      readonly id: string;
      readonly tool: string;
      readonly sessionID?: string;
      readonly input?: unknown;
    } & (
      | {
          readonly status: 'completed';
          readonly result?: { readonly metadata?: unknown };
        }
      | { readonly status: 'error'; readonly error?: unknown }
    ),
  ): Promise<void> => {
    const payload =
      event.status === 'completed'
        ? {
            id: event.id,
            tool: event.tool,
            sessionID: Session.ID.make(event.sessionID ?? 'ses_parent'),
            input: event.input ?? {},
            status: 'completed' as const,
            result: event.result ?? {},
          }
        : {
            id: event.id,
            tool: event.tool,
            sessionID: Session.ID.make(event.sessionID ?? 'ses_parent'),
            input: event.input ?? {},
            status: 'error' as const,
            error: event.error ?? new Error('tool failed'),
          };
    await Effect.runPromise(
      afterHook(payload).pipe(
        Effect.provide(Logger.layer([logger])),
        Effect.provideService(References.MinimumLogLevel, 'Debug'),
      ),
    );
  };

  const prompt = async (sessionID = 'ses_parent'): Promise<void> => {
    await Effect.runPromise(
      promptHook({ sessionID: Session.ID.make(sessionID) }).pipe(
        Effect.provide(Logger.layer([logger])),
        Effect.provideService(References.MinimumLogLevel, 'Debug'),
      ),
    );
  };

  const close = () => Effect.runPromise(Scope.close(scope, Exit.void));

  return { run, after, prompt, close, logs, generated, agentLookups, transports, instructionPuts, instructionRemoves };
}

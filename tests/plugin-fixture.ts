import { expect } from 'bun:test';

import { Session } from '@opencode/schema/session';
import { Effect, Exit, Logger, Option, References, Scope, Stream } from 'effect';

import { attachRouter, createPlugin } from '../src/index';
import type { RouterDependencies, RouterHostContext } from '../src/index';
import { jevTransportError } from '../src/jev';
import type { JevAnswers } from '../src/jev';
import { modelMetadataLoadError } from '../src/models-dev';
import type { CatalogModel, RawRouterOptions } from '../src/runtime';

export const cheapAnswers: JevAnswers = {
  kind: { type: 'choice', choice: 'search', confidence: 1 },
  reasoning: { type: 'score', score: 0, confidence: 1 },
  keep_parent: { type: 'noul', noul: 0 },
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
  models?: ReadonlyArray<CatalogModel>;
  loadModels?: () => Effect.Effect<{ readonly data: ReadonlyArray<CatalogModel> }, unknown>;
  modelsFail?: boolean;
  metadataFails?: boolean;
  loadMetadata?: RouterDependencies['loadModelMetadata'];
  events?: Stream.Stream<unknown, unknown>;
  sessionFails?: boolean;
  instructionFails?: boolean;
  options?: RawRouterOptions;
  key?: string;
  answers?: JevAnswers;
  askFails?: boolean;
};

type ToolHookCallback = Parameters<RouterHostContext['tool']['hook']>[1];
type PromptHookCallback = Parameters<RouterHostContext['session']['hook']>[1];

export const parentCaller: CallerSession = { model: { providerID: 'claude-agent', id: 'opus', variant: 'high' } };

export async function setupPlugin(setup: Setup = {}) {
  const logs: Array<string> = [];
  const asked: Array<unknown> = [];
  const agentLookups: Array<unknown> = [];
  const transports: Array<unknown> = [];
  const instructionPuts: Array<{ readonly sessionID: string; readonly key: string; readonly value: string }> = [];
  const instructionRemoves: Array<{ readonly sessionID: string; readonly key: string }> = [];
  let toolHook!: ToolHookCallback;
  let promptHook!: PromptHookCallback;

  const ctx: RouterHostContext = {
    options: setup.options ?? {},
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

        return Effect.succeed({ data: setup.agentModel === undefined ? {} : { model: setup.agentModel } });
      },
    },
    event: {
      subscribe: () => setup.events ?? Stream.empty,
    },
    tool: {
      hook: (name, callback) =>
        Effect.sync(() => {
          expect(name).toBe('execute.before');
          toolHook = callback;

          return { dispose: Effect.void };
        }),
    },
  };

  const dependencies: Partial<RouterDependencies> = {
    apiKey: () => Effect.succeed(Option.fromNullishOr(setup.key)),
    loadModelMetadata:
      setup.loadMetadata ??
      (() =>
        setup.metadataFails
          ? Effect.fail(modelMetadataLoadError(new Error('metadata unavailable')))
          : Effect.succeed({ providers: {}, models: {} })),
    ask: (request) => {
      asked.push(request);
      if (setup.askFails) {
        return Effect.fail(jevTransportError('request', new Error('Jev unavailable')));
      }

      return Effect.succeed(setup.answers ?? cheapAnswers);
    },
  };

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

  const run = async <T extends object>(tool: string, input: T, sessionID = 'ses_parent'): Promise<T> => {
    await Effect.runPromise(
      toolHook({ tool, sessionID: Session.ID.make(sessionID), input }).pipe(
        Effect.provide(Logger.layer([logger])),
        Effect.provideService(References.MinimumLogLevel, 'Debug'),
      ),
    );

    return input;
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

  return { run, prompt, close, logs, asked, agentLookups, transports, instructionPuts, instructionRemoves };
}

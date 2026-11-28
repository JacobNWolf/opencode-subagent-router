import { expect } from 'bun:test';

import { Session } from '@opencode/schema/session';
import { Effect, Logger, Option, References } from 'effect';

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

export type Setup = {
  caller?: { parentID?: string; model?: { providerID: string; id: string; variant?: string } };
  agentModel?: unknown;
  models?: ReadonlyArray<CatalogModel>;
  modelsFail?: boolean;
  metadataFails?: boolean;
  sessionFails?: boolean;
  options?: RawRouterOptions;
  key?: string;
  answers?: JevAnswers;
  askFails?: boolean;
};

type HookCallback = Parameters<RouterHostContext['tool']['hook']>[1];

export const parentCaller = { model: { providerID: 'claude-agent', id: 'opus', variant: 'high' } };

export async function setupPlugin(setup: Setup = {}) {
  const logs: Array<string> = [];
  const asked: Array<unknown> = [];
  const agentLookups: Array<unknown> = [];
  const transports: Array<unknown> = [];
  let hook!: HookCallback;

  const ctx: RouterHostContext = {
    options: setup.options ?? {},
    model: {
      list: () =>
        setup.modelsFail
          ? Effect.fail(new Error('models unavailable'))
          : Effect.succeed({ data: setup.models ?? [opus] }),
    },
    session: {
      get: () =>
        setup.sessionFails
          ? Effect.fail(new Error('session unavailable'))
          : Effect.succeed(setup.caller ?? parentCaller),
    },
    agent: {
      get: (input) => {
        agentLookups.push(input);

        return Effect.succeed({ data: setup.agentModel === undefined ? {} : { model: setup.agentModel } });
      },
    },
    tool: {
      hook: (name, callback) =>
        Effect.sync(() => {
          expect(name).toBe('execute.before');
          hook = callback;

          return { dispose: Effect.void };
        }),
    },
  };

  const dependencies: Partial<RouterDependencies> = {
    apiKey: () => Effect.succeed(Option.fromNullishOr(setup.key)),
    loadModelMetadata: () =>
      setup.metadataFails
        ? Effect.fail(modelMetadataLoadError(new Error('metadata unavailable')))
        : Effect.succeed({ providers: {}, models: {} }),
    ask: (request) => {
      asked.push(request);
      if (setup.askFails) {
        return Effect.fail(jevTransportError('request', new Error('Jev unavailable')));
      }

      return Effect.succeed(setup.answers ?? cheapAnswers);
    },
  };

  expect(createPlugin(dependencies).id).toBe('opencode-subagent-router');
  await Effect.runPromise(Effect.scoped(attachRouter(dependencies, ctx)));

  const logger = Logger.make(({ message, fiber }) => {
    logs.push(String(Array.isArray(message) ? message[0] : message));
    transports.push(fiber.getRef(References.CurrentLogAnnotations).transport);
  });

  const run = async <T extends object>(tool: string, input: T): Promise<T> => {
    await Effect.runPromise(
      hook({ tool, sessionID: Session.ID.make('ses_parent'), input }).pipe(
        Effect.provide(Logger.layer([logger])),
        Effect.provideService(References.MinimumLogLevel, 'Debug'),
      ),
    );

    return input;
  };

  return { run, logs, asked, agentLookups, transports };
}

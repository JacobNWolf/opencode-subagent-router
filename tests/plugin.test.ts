import { describe, expect, test } from 'bun:test';

import type { Model as ModelsDevModel } from '@opencode-ai/models';
import { Model } from '@opencode/plugin/effect';
import type { Plugin as V2 } from '@opencode/plugin/effect';
import { Deferred, Effect, Queue, Stream } from 'effect';
import { keyBy } from 'es-toolkit';

import type { EvalResult } from '../src/evaluate';
import plugin from '../src/index';
import type { RouterHostContext } from '../src/index';
import { INSTRUCTION_KEY } from '../src/instructions';
import { catalogFromModelsJson } from '../src/models-dev';
import type { CatalogModel } from '../src/runtime';
import { cheapEval, opus, parentCaller, setupPlugin, sonnet } from './plugin-fixture';
import type { CallerSession } from './plugin-fixture';

type Assert<T extends true> = T;
type HostContextCompatible = Assert<V2.Context extends RouterHostContext ? true : false>;
const hostContextCompatible: HostContextCompatible = true;

type TaskInput = {
  agent?: string;
  prompt?: string;
  model?: string;
  sessionID?: string;
};

const hardEval: EvalResult = { ...cheapEval, choice: 'keep', kind: 'diagnosis' };
const task = (overrides: TaskInput = {}): TaskInput => ({ agent: 'explore', prompt: 'find files', ...overrides });

const createEventEmitter = () => {
  const queue = Effect.runSync(
    Queue.unbounded<{ readonly event?: unknown; readonly barrier?: Deferred.Deferred<void> }>(),
  );
  const events = Stream.fromQueue(queue).pipe(
    Stream.mapEffect(({ event, barrier }) =>
      barrier ? Deferred.succeed(barrier, undefined).pipe(Effect.as(undefined)) : Effect.succeed(event),
    ),
    Stream.filter((event): event is NonNullable<typeof event> => event !== undefined),
  );
  const emit = (event: unknown) =>
    Effect.runPromise(
      Effect.gen(function* () {
        const barrier = yield* Deferred.make<void>();
        yield* Queue.offer(queue, { event });
        yield* Queue.offer(queue, { barrier });
        yield* Deferred.await(barrier);
      }),
    );
  return { events, emit };
};

const anthropicModel = (
  id: string,
  name: string,
  family: NonNullable<ModelsDevModel['family']>,
  input: number,
  output: number,
): ModelsDevModel => ({
  id,
  name,
  description: name,
  family,
  attachment: false,
  reasoning: true,
  tool_call: true,
  release_date: '2026-10-01',
  last_updated: '2026-10-01',
  modalities: { input: ['text'], output: ['text'] },
  open_weights: false,
  cost: { input, output },
  limit: { context: 1_000_000, output: 128_000 },
});

const anthropicCatalog = (models: ReadonlyArray<ModelsDevModel>) =>
  catalogFromModelsJson({
    anthropic: {
      id: 'anthropic',
      env: [],
      npm: '@ai-sdk/anthropic',
      name: 'Anthropic',
      doc: 'https://example.test',
      models: keyBy(models, (model) => model.id),
    },
  });

type GatewayModelsDevModel = ModelsDevModel & { readonly canonical_model_id?: string };

const geminiModelDev = (name: string, input: number, output: number, releaseDate: string): GatewayModelsDevModel => ({
  id: `google/gemini-4-${name}`,
  name: `Gemini 4 ${name[0]?.toUpperCase()}${name.slice(1)}`,
  description: name,
  family: 'gemini',
  attachment: false,
  reasoning: true,
  tool_call: true,
  release_date: releaseDate,
  last_updated: releaseDate,
  modalities: { input: ['text', 'image', 'video', 'audio', 'pdf'], output: ['text'] },
  open_weights: false,
  cost: { input, output },
  limit: { context: 1_048_576, output: 65_536 },
  canonical_model_id: `google/gemini-4-${name}`,
});

const openrouterCatalog = (models: ReadonlyArray<GatewayModelsDevModel>) =>
  catalogFromModelsJson({
    openrouter: {
      id: 'openrouter',
      env: [],
      npm: '@ai-sdk/openrouter',
      name: 'OpenRouter',
      doc: 'https://example.test',
      models: keyBy(models, (model) => model.id),
    },
  });

const geminiModel = (name: string, input: number, output: number, released: string): CatalogModel => ({
  id: `google/gemini-4-${name}`,
  modelID: `google/gemini-4-${name}`,
  providerID: 'openrouter',
  name: `Gemini 4 ${name[0]?.toUpperCase()}${name.slice(1)}`,
  family: 'gemini',
  capabilities: { tools: true, input: ['text', 'image', 'video', 'audio', 'pdf'], output: ['text'] },
  limit: { context: 1_048_576, output: 65_536 },
  cost: [{ input, output }],
  time: { released: Date.parse(released) },
  variants: [{ id: 'low' }, { id: 'high' }],
});

describe('subagent routing', () => {
  test('exports the plugin definition', () => {
    expect(hostContextCompatible).toBeTrue();
    expect(plugin.id).toBe('opencode-subagent-router');
    expect(plugin.effect).toBeFunction();
  });

  test('ignores other tools, follow-ups, and pinned models', async () => {
    const fixture = await setupPlugin({ models: [opus, sonnet] });
    expect(await fixture.run('read', { filePath: 'x' })).toEqual({ filePath: 'x' });
    expect(await fixture.run('subagent', { malformed: true })).toEqual({ malformed: true });
    expect(fixture.logs).toEqual([]);

    expect(await fixture.run('subagent', task({ sessionID: 'child' }))).toEqual(task({ sessionID: 'child' }));
    expect(fixture.logs.at(-1)).toBe('follow_up');

    expect(await fixture.run('subagent', task({ model: 'claude-agent/sonnet' }))).toEqual(
      task({ model: 'claude-agent/sonnet' }),
    );
    expect(fixture.logs.at(-1)).toBe('pinned_model');

    const agentPinned = await setupPlugin({ agentModel: { providerID: 'claude-agent', id: 'sonnet' } });
    expect(await agentPinned.run('subagent', task())).toEqual(task());
    expect(agentPinned.logs.at(-1)).toBe('pinned_model');
    expect(fixture.generated).toEqual([]);
  });

  test('validates parent-chosen models and strips invalid ones', async () => {
    const fixture = await setupPlugin({ models: [opus, sonnet] });

    expect(await fixture.run('subagent', task({ model: 'claude-agent/opus#high' }))).toEqual(
      task({ model: 'claude-agent/opus#high' }),
    );
    expect(fixture.logs.at(-1)).toBe('parent_kept');

    expect(await fixture.run('subagent', task({ model: 'claude-agent/opus#low' }))).toEqual(
      task({ model: 'claude-agent/opus#low' }),
    );
    expect(fixture.logs.at(-1)).toBe('parent_downgraded');

    expect(await fixture.run('subagent', task({ model: 'claude-agent/nonexistent' }))).toEqual(task());
    expect(fixture.logs.at(-1)).toBe('invalid_parent_model');
    expect(fixture.generated).toEqual([]);

    const emptyCatalog = await setupPlugin({ models: [] });
    expect(await emptyCatalog.run('subagent', task({ model: 'claude-agent/sonnet' }))).toEqual(task());
    expect(emptyCatalog.logs.at(-1)).toBe('invalid_parent_model');

    const unavailableCatalog = await setupPlugin({ modelsFail: true });
    expect(await unavailableCatalog.run('subagent', task({ model: 'claude-agent/sonnet' }))).toEqual(
      task({ model: 'claude-agent/sonnet' }),
    );
    expect(unavailableCatalog.logs).toContain('catalog_load_failed');
    expect(unavailableCatalog.logs.at(-1)).toBe('pinned_model');
  });

  test('skips fallback evaluator when mode is parent or evaluator is none', async () => {
    const parentMode = await setupPlugin({ options: { mode: 'parent' } });
    expect(await parentMode.run('subagent', task())).toEqual(task());
    expect(parentMode.logs.at(-1)).toBe('parent_omitted');
    expect(parentMode.generated).toEqual([]);

    const disabled = await setupPlugin({ options: { evaluator: 'none' } });
    expect(await disabled.run('subagent', task())).toEqual(task());
    expect(disabled.logs.at(-1)).toBe('evaluator_disabled');
    expect(disabled.generated).toEqual([]);
  });

  test('skips nested callers and callers without a model', async () => {
    const nested = await setupPlugin({ caller: { parentID: 'root', ...parentCaller } });
    await nested.run('subagent', task());
    expect(nested.logs.at(-1)).toBe('not_primary_child');

    const unknown = await setupPlugin({ caller: {} });
    await unknown.run('subagent', task());
    expect(unknown.logs.at(-1)).toBe('parent_model_unavailable');
  });

  test('sets the fast model and variant for cheap work using lowest rung as evaluator', async () => {
    const fixture = await setupPlugin({ options: { timeoutMs: 321 } });
    expect(await fixture.run('subagent', task())).toEqual(task({ model: 'claude-agent/opus#low' }));
    expect(fixture.generated).toHaveLength(1);
    expect(fixture.generated[0]?.model).toEqual(Model.Ref.parse('claude-agent/opus#low'));
    expect(fixture.generated[0]?.prompt).toContain('Subagent: explore');
    expect(fixture.generated[0]?.prompt).toContain('find files');
    expect(fixture.logs.at(-1)).toBe('cheap_task');
  });

  test('uses an explicit evaluator model when configured', async () => {
    const fixture = await setupPlugin({ options: { evaluator: 'claude-agent/sonnet#low' } });
    expect(await fixture.run('subagent', task())).toEqual(task({ model: 'claude-agent/opus#low' }));
    expect(fixture.generated[0]?.model).toEqual(Model.Ref.parse('claude-agent/sonnet#low'));
  });

  test('writes a target without a variant from an explicit route', async () => {
    const fixture = await setupPlugin({
      caller: { model: { providerID: 'claude-agent', id: 'opus' } },
      options: { routes: [{ parent: { model: 'claude-agent/opus' }, fast: { model: 'claude-agent/sonnet' } }] },
    });
    expect((await fixture.run('subagent', task())).model).toBe('claude-agent/sonnet');
  });

  test('keeps the parent for hard work or without a target', async () => {
    const hard = await setupPlugin({ evaluation: hardEval });
    expect(await hard.run('subagent', task())).toEqual(task());
    expect(hard.logs.at(-1)).toBe('hard_task');

    const noTarget = await setupPlugin({ caller: { model: { providerID: 'claude-agent', id: 'opus' } } });
    expect(await noTarget.run('subagent', task())).toEqual(task());
    expect(noTarget.logs.at(-1)).toBe('no_fast_target');
  });

  test('fails open on OpenCode and evaluator errors', async () => {
    const session = await setupPlugin({ sessionFails: true });
    expect(await session.run('subagent', task())).toEqual(task());
    expect(session.logs.at(-1)).toBe('routing_failed');

    const catalog = await setupPlugin({ modelsFail: true });
    expect(await catalog.run('subagent', task())).toEqual(task());
    expect(catalog.logs).toContain('catalog_load_failed');

    const metadata = await setupPlugin({ metadataFails: true });
    await metadata.run('subagent', task());
    expect(metadata.logs).toContain('model_metadata_load_failed');

    const evaluator = await setupPlugin({ generateFails: true });
    expect(await evaluator.run('subagent', task())).toEqual(task());
    expect(evaluator.logs.at(-1)).toBe('routing_failed');
  });

  test('picks the chosen rung of an explicit route ladder', async () => {
    const routes = [
      {
        parent: { model: 'claude-agent/opus' },
        fast: [
          { model: 'claude-agent/haiku', variant: 'low' },
          { model: 'claude-agent/sonnet', variant: 'low' },
        ],
      },
    ];
    const { run, generated } = await setupPlugin({
      options: { routes },
      evaluation: { choice: 1, confidence: 0.9, kind: 'implementation' },
    });
    expect((await run('subagent', task())).model).toBe('claude-agent/sonnet#low');
    expect(generated[0]?.model).toEqual(Model.Ref.parse('claude-agent/haiku#low'));
  });

  test('invalidates cached catalog and metadata on model refresh events', async () => {
    const queue = Effect.runSync(Queue.unbounded<{ readonly type: string }>());
    let modelLoads = 0;
    let metadataLoads = 0;
    let currentModels: ReadonlyArray<CatalogModel> = [{ ...opus, variants: [{ id: 'high' }] }];

    const fixture = await setupPlugin({
      events: Stream.fromQueue(queue),
      loadModels: () => {
        modelLoads += 1;
        return Effect.succeed({ data: currentModels });
      },
      loadMetadata: () => {
        metadataLoads += 1;
        return Effect.succeed({ providers: {}, models: {} });
      },
    });

    try {
      expect(await fixture.run('subagent', task())).toEqual(task());
      expect(modelLoads).toBe(1);
      expect(metadataLoads).toBe(1);

      expect(await fixture.run('subagent', task())).toEqual(task());
      expect(modelLoads).toBe(1);
      expect(metadataLoads).toBe(1);

      currentModels = [opus];
      await Effect.runPromise(Queue.offer(queue, { type: 'model.updated' }));
      await Bun.sleep(10);

      expect(await fixture.run('subagent', task())).toEqual(task({ model: 'claude-agent/opus#low' }));
      expect(modelLoads).toBe(2);
      expect(metadataLoads).toBe(2);
    } finally {
      await fixture.close();
    }
  });

  test('retries with live metadata when the cached catalog predates the parent model', async () => {
    const opusEntry = anthropicModel('claude-opus-5-5', 'Claude Opus 5.5', 'claude-opus', 4, 20);
    const stale = anthropicCatalog([opusEntry]);
    const live = anthropicCatalog([
      opusEntry,
      anthropicModel('claude-fable-5-2', 'Claude Fable 5.2', 'claude-fable', 10, 50),
    ]);
    const fable: CatalogModel = { ...opus, id: 'fable', modelID: 'fable', name: 'Fable 5.2' };
    const caller = { model: { providerID: 'claude-agent', id: 'fable', variant: 'high' } };

    const offline = await setupPlugin({ caller, models: [fable, opus], loadMetadata: () => Effect.succeed(stale) });
    expect((await offline.run('subagent', task())).model).toBe('claude-agent/fable#low');
    expect(offline.logs).toContain('live_model_metadata_load_failed');

    const stillStale = await setupPlugin({
      caller,
      models: [fable, opus],
      loadMetadata: () => Effect.succeed(stale),
      loadLiveMetadata: () => Effect.succeed(stale),
    });
    expect((await stillStale.run('subagent', task())).model).toBe('claude-agent/fable#low');
    expect(stillStale.logs).not.toContain('model_metadata_live_fallback');

    let liveLoads = 0;
    const fixture = await setupPlugin({
      caller,
      models: [fable, opus],
      loadMetadata: () => Effect.succeed(stale),
      loadLiveMetadata: () => {
        liveLoads += 1;
        return Effect.succeed(live);
      },
    });
    expect((await fixture.run('subagent', task())).model).toBe('claude-agent/opus#low');
    expect((await fixture.run('subagent', task())).model).toBe('claude-agent/opus#low');
    expect(fixture.logs).toContain('model_metadata_live_fallback');
    expect(liveLoads).toBe(1);
  });

  test('retries with live metadata when the cached catalog lacks a cheaper Gemini model', async () => {
    const neonEntry = geminiModelDev('neon', 3, 15, '2026-11-18');
    const hydrogenEntry = geminiModelDev('hydrogen', 1.5, 7.5, '2026-11-12');
    const stale = openrouterCatalog([neonEntry]);
    const live = openrouterCatalog([neonEntry, hydrogenEntry]);
    const caller = { model: { providerID: 'openrouter', id: 'google/gemini-4-neon', variant: 'high' } };
    const models = [geminiModel('neon', 3, 15, '2026-11-18'), geminiModel('hydrogen', 1.5, 7.5, '2026-11-12')];

    const fresh = await setupPlugin({ caller, models, loadMetadata: () => Effect.succeed(live) });
    expect((await fresh.run('subagent', task())).model).toBe('openrouter/google/gemini-4-hydrogen#low');

    const offline = await setupPlugin({ caller, models, loadMetadata: () => Effect.succeed(stale) });
    expect((await offline.run('subagent', task())).model).toBe('openrouter/google/gemini-4-neon#low');
    expect(offline.logs).toContain('live_model_metadata_load_failed');

    let liveLoads = 0;
    const fixture = await setupPlugin({
      caller,
      models,
      loadMetadata: () => Effect.succeed(stale),
      loadLiveMetadata: () => {
        liveLoads += 1;
        return Effect.succeed(live);
      },
    });
    expect((await fixture.run('subagent', task())).model).toBe('openrouter/google/gemini-4-hydrogen#low');
    expect(fixture.logs).toContain('model_metadata_live_fallback');
    expect(liveLoads).toBe(1);
  });

  test('logs when the event stream fails', async () => {
    const fixture = await setupPlugin({
      events: Stream.fail(new Error('stream down')),
    });
    try {
      await Bun.sleep(10);
      expect(fixture.logs).toContain('event_subscribe_failed');
    } finally {
      await fixture.close();
    }
  });

  test('syncs routing instructions on prompt, memoizes updates, and evicts on session.deleted', async () => {
    const allowDelete = Effect.runSync(Deferred.make<void>());
    const deleteHandled = Effect.runSync(Deferred.make<void>());
    const events = Stream.fromEffect(
      Deferred.await(allowDelete).pipe(Effect.as({ type: 'session.deleted', data: { sessionID: 'ses_root' } })),
    ).pipe(Stream.concat(Stream.fromEffect(Deferred.succeed(deleteHandled, undefined)).pipe(Stream.drain)));
    let currentCaller: CallerSession = parentCaller;

    const fixture = await setupPlugin({
      events,
      getCaller: () => currentCaller,
    });

    try {
      await fixture.prompt('ses_root');
      expect(fixture.instructionPuts).toHaveLength(1);
      expect(fixture.instructionPuts[0]?.sessionID).toBe('ses_root');
      expect(fixture.instructionPuts[0]?.key).toBe(INSTRUCTION_KEY);
      expect(fixture.instructionPuts[0]?.value).toContain('`claude-agent/opus#low` (focused):');
      expect(fixture.instructionPuts[0]?.value).toContain('`claude-agent/opus#high` (parent):');

      // Second prompt with unchanged ladder does not rewrite instructions.
      await fixture.prompt('ses_root');
      expect(fixture.instructionPuts).toHaveLength(1);

      // Switching to a model with no ladder removes the instruction entry once.
      currentCaller = { model: { providerID: 'claude-agent', id: 'opus' } };
      await fixture.prompt('ses_root');
      expect(fixture.instructionRemoves).toEqual([{ sessionID: 'ses_root', key: INSTRUCTION_KEY }]);

      await fixture.prompt('ses_root');
      expect(fixture.instructionRemoves).toHaveLength(1);

      // Evicting on session.deleted forces a fresh write if the session ID reappears.
      currentCaller = parentCaller;
      await fixture.prompt('ses_root');
      expect(fixture.instructionPuts).toHaveLength(2);

      await Effect.runPromise(Deferred.succeed(allowDelete, undefined));
      await Effect.runPromise(Deferred.await(deleteHandled));

      await fixture.prompt('ses_root');
      expect(fixture.instructionPuts).toHaveLength(3);
    } finally {
      await fixture.close();
    }
  });

  test('skips instruction sync in classifier mode, for nested sessions, or without a model, and fails open on errors', async () => {
    const classifier = await setupPlugin({ options: { mode: 'classifier' } });
    await classifier.prompt();
    expect(classifier.instructionPuts).toEqual([]);
    expect(classifier.instructionRemoves).toEqual([]);

    const nested = await setupPlugin({ caller: { parentID: 'root', ...parentCaller } });
    await nested.prompt();
    expect(nested.instructionPuts).toEqual([]);

    const noModel = await setupPlugin({ caller: {} });
    await noModel.prompt();
    expect(noModel.instructionPuts).toEqual([]);

    const failing = await setupPlugin({ instructionFails: true });
    await failing.prompt();
    expect(failing.logs).toContain('instruction_sync_failed');

    const failingRemove = await setupPlugin({
      caller: { model: { providerID: 'claude-agent', id: 'opus' } },
      instructionFails: true,
    });
    await failingRemove.prompt();
    expect(failingRemove.logs).toContain('instruction_sync_failed');
  });

  test('pins session routing instructions across background catalog refreshes until the parent model changes', async () => {
    const { events, emit } = createEventEmitter();

    let currentModels: ReadonlyArray<CatalogModel> = [opus];
    let currentCaller: CallerSession = parentCaller;
    const haikuEntry = anthropicModel('claude-haiku-5-5', 'Claude Haiku 5.5', 'claude-haiku', 0.1, 0.5);
    const opusEntry = anthropicModel('claude-opus-5-5', 'Claude Opus 5.5', 'claude-opus', 4, 20);
    const haiku: CatalogModel = { ...opus, id: 'haiku', modelID: 'haiku', name: 'Haiku 5.5' };

    const fixture = await setupPlugin({
      events,
      getCaller: () => currentCaller,
      loadModels: () => Effect.succeed({ data: currentModels }),
      loadMetadata: () => Effect.succeed(anthropicCatalog([opusEntry, haikuEntry])),
    });

    try {
      await fixture.prompt('ses_pinned');
      expect(fixture.instructionPuts).toHaveLength(1);
      expect(fixture.instructionPuts[0]?.value).not.toContain('claude-agent/haiku');

      // Background refresh introduces a new cheaper model, but the parent stays on opus#high so instructions remain pinned.
      currentModels = [opus, haiku];
      await emit({ type: 'model.updated' });
      await fixture.prompt('ses_pinned');
      expect(fixture.instructionPuts).toHaveLength(1);

      // Switching parent model explicitly re-syncs instructions with the refreshed catalog.
      currentCaller = { model: { providerID: 'claude-agent', id: 'opus', variant: 'max' } };
      await fixture.prompt('ses_pinned');
      expect(fixture.instructionPuts).toHaveLength(2);
      expect(fixture.instructionPuts[1]?.value).toContain('claude-agent/haiku#low');
    } finally {
      await fixture.close();
    }
  });

  test('does not pin degraded instructions on catalog outage, clears obsolete instructions on parent switch, and re-checks price ceilings on recovery', async () => {
    const { events, emit } = createEventEmitter();
    let attempts = 0;
    let currentCaller: CallerSession = parentCaller;
    const opusEntry = anthropicModel('claude-opus-5-5', 'Claude Opus 5.5', 'claude-opus', 1, 2);
    const expensiveSonnetEntry = anthropicModel('claude-sonnet-5-5', 'Claude Sonnet 5.5', 'claude-sonnet', 9, 15);

    const fixture = await setupPlugin({
      options: {
        routes: [{ parent: { model: 'claude-agent/opus#high' }, fast: { model: 'claude-agent/sonnet#low' } }],
      },
      events,
      getCaller: () => currentCaller,
      loadModels: () => {
        attempts += 1;
        return attempts === 1 || attempts === 3
          ? Effect.fail(new Error('temporary outage'))
          : Effect.succeed({ data: [opus, sonnet] });
      },
      loadMetadata: () => Effect.succeed(anthropicCatalog([opusEntry, expensiveSonnetEntry])),
    });

    try {
      // 1. Catalog outage must NOT pin an unverified over-budget explicit route.
      await fixture.prompt('ses_recover');
      expect(attempts).toBe(1);
      expect(fixture.instructionPuts).toHaveLength(0);
      expect(fixture.instructionRemoves).toHaveLength(0);

      // 2. Once catalog recovers, pricing rejects over-budget sonnet and pins opus#low.
      await fixture.prompt('ses_recover');
      expect(attempts).toBe(2);
      expect(fixture.instructionPuts).toHaveLength(1);
      expect(fixture.instructionPuts[0]?.value).toContain('claude-agent/opus#low');
      expect(fixture.instructionPuts[0]?.value).not.toContain('claude-agent/sonnet');

      // 3. Switching parent model during a catalog outage removes obsolete instructions and leaves session eligible for retry.
      await emit({ type: 'model.updated' });
      currentCaller = { model: { providerID: 'claude-agent', id: 'sonnet', variant: 'low' } };
      await fixture.prompt('ses_recover');
      expect(attempts).toBe(3);
      expect(fixture.instructionRemoves).toHaveLength(1);

      // 4. After recovery, sonnet#low resolves cleanly against the cheaper opus model and puts fresh instructions.
      await fixture.prompt('ses_recover');
      expect(attempts).toBe(4);
      expect(fixture.instructionPuts).toHaveLength(2);
      expect(fixture.instructionPuts[1]?.value).toContain('`claude-agent/sonnet#low` (parent)');
      expect(fixture.instructionPuts[1]?.value).toContain('claude-agent/opus#low');
    } finally {
      await fixture.close();
    }
  });

  test('trips circuit breaker on transient provider errors, steps up native/evaluator/T3 calls, and recovers before expiry on confirmed native success', async () => {
    const { events, emit } = createEventEmitter();

    let now = 50_000;
    const haikuEntry = anthropicModel('claude-haiku-5-5', 'Claude Haiku 5.5', 'claude-haiku', 0.1, 0.5);
    const sonnetEntry = anthropicModel('claude-sonnet-5-5', 'Claude Sonnet 5.5', 'claude-sonnet', 2, 10);
    const opusEntry = anthropicModel('claude-opus-5-5', 'Claude Opus 5.5', 'claude-opus', 4, 20);
    const haiku: CatalogModel = { ...opus, id: 'haiku', modelID: 'haiku', name: 'Haiku 5.5' };

    const fixture = await setupPlugin({
      models: [opus, sonnet, haiku],
      events,
      now: () => now,
      loadMetadata: () => Effect.succeed(anthropicCatalog([opusEntry, sonnetEntry, haikuEntry])),
    });

    try {
      // 1. Concurrent runs start on haiku#low; the first hits HTTP 429 with 60s Retry-After -> trips circuit breaker.
      await fixture.run('subagent', task({ model: 'claude-agent/haiku#low' }), 'ses_root', 'call_429');
      await fixture.run('subagent', task({ model: 'claude-agent/haiku#low' }), 'ses_root', 'call_unconfirmed_native');
      await fixture.run('subagent', task({ model: 'claude-agent/haiku#low' }), 'ses_root', 'call_inflight_ok');
      await fixture.run(
        'mcp__t3_code__delegate_task',
        {
          task: 'inflight t3',
          role: 'research',
          target: { model: 'claude-agent/haiku', options: [{ id: 'variant', value: 'low' }] },
        },
        'ses_root',
        'call_t3_inflight',
      );
      await fixture.after({
        id: 'call_429',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_429', status: 'running' } },
      });
      await emit({
        type: 'session.execution.failed',
        data: { sessionID: 'ses_429', error: { status: 429, retryAfterMs: 60_000 } },
      });

      // Completing a T3 launch OR a native call without a Succeeded child terminal must NOT clear the active cooldown.
      await fixture.after({
        id: 'call_t3_inflight',
        tool: 'mcp__t3_code__delegate_task',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_t3_inflight', status: 'running' } },
      });
      await emit({
        type: 'session.tool.progress',
        data: { id: 'call_unconfirmed_native', metadata: { sessionID: 'ses_unconfirmed' } },
      });
      await fixture.after({
        id: 'call_unconfirmed_native',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_unconfirmed' } },
      });

      // 2. Parent-chosen haiku#low still steps up to healthy sonnet#low.
      const parentChoice = await fixture.run(
        'subagent',
        task({ model: 'claude-agent/haiku#low' }),
        'ses_root',
        'call_stepped_parent',
      );
      expect(parentChoice.model).toBe('claude-agent/sonnet#low');
      expect(fixture.logs.at(-1)).toBe('circuit_breaker_step_up');

      // 3. Fallback evaluator skips open haiku#low (runs on sonnet#low) and steps up evaluator choice 0 (haiku) -> sonnet#low.
      const evalChoice = await fixture.run('subagent', task(), 'ses_root', 'call_stepped_eval');
      expect(evalChoice.model).toBe('claude-agent/sonnet#low');
      expect(fixture.generated.at(-1)?.model).toEqual(Model.Ref.parse('claude-agent/sonnet#low'));
      expect(fixture.logs.at(-1)).toBe('circuit_breaker_step_up');

      // 4. T3 delegate_task also steps up cleanly when haiku is in cooldown.
      const t3Input = {
        task: 'find files',
        role: 'research',
        target: { model: 'claude-agent/haiku', options: [{ id: 'variant', value: 'low' }] },
      };
      await fixture.run('mcp__t3_code__delegate_task', t3Input, 'ses_root', 'call_t3_step');
      expect(t3Input.target.model).toBe('claude-agent/sonnet');
      expect(fixture.logs.at(-1)).toBe('circuit_breaker_step_up');

      // 5. Confirmed native success (session.execution.succeeded) clears cooldown BEFORE the 60s expiry.
      now += 1000;
      await fixture.after({
        id: 'call_inflight_ok',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_inflight_ok', status: 'running' } },
      });
      await emit({ type: 'session.execution.succeeded', data: { sessionID: 'ses_inflight_ok' } });

      const recoveredBeforeExpiry = await fixture.run(
        'subagent',
        task({ model: 'claude-agent/haiku#low' }),
        'ses_root',
        'call_recovered_early',
      );
      expect(recoveredBeforeExpiry.model).toBe('claude-agent/haiku#low');
      expect(fixture.logs.at(-1)).toBe('parent_downgraded');

      // 6. Malformed optional event fields (started, assistantMessageID, tokens, error: null) never discard valid events.
      await emit({ type: 'unknown.event', data: { bad: true } });
      await emit({
        type: 'session.step.started',
        created: 1000,
        data: { sessionID: 'ses_429', assistantMessageID: 123, started: 'bad' },
      });
      await emit({
        type: 'session.step.ended',
        data: {
          sessionID: 'ses_429',
          assistantMessageID: 123,
          tokens: { input: 'bad' },
          finish: 'length',
          files: ['src/index.ts'],
        },
      });
      await emit({
        type: 'session.execution.failed',
        data: { sessionID: 'ses_429', error: null },
      });
    } finally {
      await fixture.close();
    }
  });

  test('enforces circuit breaker with telemetry disabled, bypasses open explicit evaluator, and honors breaker/ceiling on refreshed lookup variants', async () => {
    const { events, emit } = createEventEmitter();
    let now = 10_000;
    // Output ratio 1/20 = 0.05 puts sonnet in the lookup tier so adding `none` genuinely transitions #low -> #none.
    const sonnetEntry = anthropicModel('claude-sonnet-5-5', 'Claude Sonnet 5.5', 'claude-sonnet', 0.2, 1);
    const opusEntry = anthropicModel('claude-opus-5-5', 'Claude Opus 5.5', 'claude-opus', 4, 20);
    let currentSonnet: CatalogModel = sonnet;

    const fixture = await setupPlugin({
      options: {
        telemetry: false,
        evaluator: 'claude-agent/sonnet#low',
      },
      events,
      now: () => now,
      loadModels: () => Effect.succeed({ data: [opus, currentSonnet] }),
      loadMetadata: () => Effect.succeed(anthropicCatalog([opusEntry, sonnetEntry])),
    });

    try {
      // Pin instructions advertising claude-agent/sonnet#low (lookup) and claude-agent/opus#low (focused).
      await fixture.prompt('ses_root');
      expect(fixture.instructionPuts[0]?.value).toContain('claude-agent/sonnet#low');

      // Synchronous tool error after confirmed 429 still trips the breaker even with telemetry: false.
      await fixture.run('subagent', task({ model: 'claude-agent/sonnet#low' }), 'ses_root', 'call_sync_429');
      await emit({
        type: 'session.tool.progress',
        data: { id: 'call_sync_429', metadata: { sessionID: 'ses_sync_429' } },
      });
      await emit({
        type: 'session.execution.failed',
        data: { sessionID: 'ses_sync_429', error: { status: 429, retryAfterMs: 60_000 } },
      });
      await fixture.after({
        id: 'call_sync_429',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'error',
        error: new Error('rate limited'),
      });

      // Refresh catalog introducing `none` on sonnet -> fresh session gets sonnet#none while ses_root stays pinned on sonnet#low.
      currentSonnet = { ...sonnet, variants: [{ id: 'none' }, { id: 'low' }, { id: 'high' }] };
      await emit({ type: 'model.updated' });
      await fixture.prompt('ses_fresh');
      expect(fixture.instructionPuts.at(-1)?.value).toContain('claude-agent/sonnet#none');

      // Explicit evaluator configured on open sonnet#low falls back to healthy opus#low instead of calling open sonnet.
      const evalWithOpenExplicit = await fixture.run('subagent', task(), 'ses_root', 'call_eval_open_explicit');
      expect(fixture.generated.at(-1)?.model).toEqual(Model.Ref.parse('claude-agent/opus#low'));
      expect(evalWithOpenExplicit.model).toBe('claude-agent/opus#low');

      // Parent follows still-pinned sonnet#low -> recognized as advertised rung and stepped up to opus#low (not treated as pinned_model).
      const afterRefresh = await fixture.run(
        'subagent',
        task({ model: 'claude-agent/sonnet#low' }),
        'ses_root',
        'call_pinned_variant',
      );
      expect(afterRefresh.model).toBe('claude-agent/opus#low');
      expect(fixture.logs.at(-1)).toBe('circuit_breaker_step_up');

      // Trip opus#low as well so ALL ladder rungs are in cooldown -> omitting model skips evaluator completely.
      await fixture.after({
        id: 'call_pinned_variant',
        tool: 'subagent',
        sessionID: 'ses_root',
        status: 'completed',
        result: { metadata: { sessionID: 'ses_opus_429', status: 'running' } },
      });
      await emit({
        type: 'session.execution.failed',
        data: { sessionID: 'ses_opus_429', error: { status: 503, retryAfterMs: 60_000 } },
      });

      const generatedBefore = fixture.generated.length;
      const allOpenChoice = await fixture.run('subagent', task(), 'ses_root', 'call_all_open');
      expect(allOpenChoice).toEqual(task());
      expect(fixture.generated).toHaveLength(generatedBefore);
      expect(fixture.logs.at(-1)).toBe('all_rungs_in_cooldown');

      // If a previously advertised rung drops out of the refreshed ladder while remaining in the catalog, it steps safely to parent.
      currentSonnet = { ...sonnet, capabilities: { tools: false, input: ['text'], output: ['text'] } };
      await emit({ type: 'models-dev.refreshed' });
      const droppedRung = await fixture.run(
        'subagent',
        task({ model: 'claude-agent/sonnet#low' }),
        'ses_root',
        'call_dropped_rung',
      );
      expect(droppedRung.model).toBe('claude-agent/opus#high');
      expect(fixture.logs.at(-1)).toBe('circuit_breaker_step_up');

      // Even after cooldown expires, an advertised rung that became ineligible falls back to parent (both native and T3).
      now += 60_000;
      const ineligibleNative = await fixture.run(
        'subagent',
        task({ model: 'claude-agent/sonnet#low' }),
        'ses_root',
        'call_ineligible_native',
      );
      expect(ineligibleNative.model).toBe('claude-agent/opus#high');
      expect(fixture.logs.at(-1)).toBe('advertised_rung_ineligible');

      const ineligibleT3 = {
        task: 'find files',
        role: 'research',
        target: { model: 'claude-agent/sonnet', options: [{ id: 'variant', value: 'low' }] },
      };
      await fixture.run('mcp__t3_code__delegate_task', ineligibleT3, 'ses_root', 'call_ineligible_t3');
      expect('target' in ineligibleT3).toBeFalse();
      expect(fixture.logs.at(-1)).toBe('advertised_rung_ineligible');
    } finally {
      await fixture.close();
    }
  });
});

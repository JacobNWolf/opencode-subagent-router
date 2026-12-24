import { describe, expect, test } from 'bun:test';

import { Model } from '@opencode/plugin/effect';

import type { RouteTarget } from '../src/routing/types';
import type { CatalogModel } from '../src/runtime';
import { cheapEval, opus, setupPlugin } from './plugin-fixture';
import type { Setup } from './plugin-fixture';

type T3TaskInput = {
  task?: unknown;
  role?: string;
  title?: string;
  isolation?: string;
  mode?: string;
  target?: unknown;
};

const t3Tool = 't3-code-544c1eaf-e4af-483b-a4c5-4ea7a38b93d8_delegate_task';
const t3Task = (overrides: T3TaskInput = {}): T3TaskInput => ({
  task: 'Explain this workspace project from its source files',
  role: 'research',
  title: 'Explain project',
  ...overrides,
});

const sol: CatalogModel = {
  ...opus,
  id: 'gpt-6.1-sol',
  modelID: 'gpt-6.1-sol',
  providerID: 'openai',
  name: 'GPT-6.1 Sol',
};
const low = { id: 'variant', value: 'low' };
const plan = { id: 'agent', value: 'plan' };
const routeTo = (fast: RouteTarget) => ({
  options: { routes: [{ parent: { model: 'openai/gpt-6.1-sol' }, fast }] },
});

const setupT3 = (setup: Setup = {}) =>
  setupPlugin({
    caller: { model: { providerID: 'openai', id: 'gpt-6.1-sol', variant: 'high' } },
    models: [sol],
    ...setup,
  });

const expectUnchanged = async (fixture: Awaited<ReturnType<typeof setupT3>>, input: T3TaskInput) => {
  const original = structuredClone(input);
  expect(await fixture.run(t3Tool, input)).toEqual(original);
};

describe('V2 T3 delegation routing', () => {
  test.each([
    t3Tool,
    't3_code_9243357a_8bb3_4ba5_9cba_66b4cb8135ab_delegate_task',
    't3-code_delegate_task',
    'mcp__t3-code__delegate_task',
    `mcp__${t3Tool}`,
    t3Tool.toUpperCase(),
  ])('routes cheap work through %s', async (tool) => {
    const fixture = await setupT3();
    expect(await fixture.run(tool, t3Task())).toEqual(
      t3Task({ target: { model: 'openai/gpt-6.1-sol', options: [low] } }),
    );
    expect(fixture.generated).toHaveLength(1);
    expect(fixture.generated[0]?.model).toEqual(Model.Ref.parse('openai/gpt-6.1-sol#low'));
    expect(fixture.generated[0]?.prompt).toContain('Subagent: research');
    expect(fixture.generated[0]?.prompt).toContain('Explain this workspace project from its source files');
    expect(fixture.agentLookups).toEqual([]);
    expect(fixture.transports).toContain('t3');
  });

  test.each([{ options: { agent: 'plan' } }, { options: [plan] }])(
    'keeps caller options in either form: %j',
    async ({ options }) => {
      const fixture = await setupT3();
      const input = t3Task({ isolation: 'worktree', mode: 'wait', target: { driverKind: 'opencode', options } });
      const original = structuredClone(input);
      expect(await fixture.run(t3Tool, input)).toEqual({
        ...original,
        target: { driverKind: 'opencode', model: 'openai/gpt-6.1-sol', options: [plan, low] },
      });
    },
  );

  test.each([{ model: 'openai/gpt-6-mini' }, { model: 'openai/gpt-6-mini', variant: 'low' }])(
    'switches models with caller options and only the routed variant: %j',
    async (fast) => {
      const routed = 'variant' in fast ? [low] : [];
      for (const variant of ['high', undefined]) {
        for (const [target, options] of [
          [undefined, routed],
          [{}, routed],
          [{ options: [plan] }, [plan, ...routed]],
          [{ options: { agent: 'plan' } }, [plan, ...routed]],
        ] as const) {
          const callerModel =
            variant === undefined
              ? { providerID: 'openai', id: 'gpt-6.1-sol' }
              : { providerID: 'openai', id: 'gpt-6.1-sol', variant };
          const fixture = await setupT3({
            ...routeTo(fast),
            caller: { model: callerModel },
          });
          const input = t3Task(target === undefined ? {} : { target });
          expect(await fixture.run(t3Tool, input)).toEqual(
            t3Task({ target: { ...target, model: 'openai/gpt-6-mini', options } }),
          );
        }
      }
    },
  );

  test('keeps the parent when only an inherited variant would change', async () => {
    const fixture = await setupT3(routeTo({ model: 'openai/gpt-6.1-sol' }));
    await expectUnchanged(fixture, t3Task());
    expect(fixture.logs.at(-1)).toBe('inherited_variant');
  });

  test('classifies tasks without a role', async () => {
    const fixture = await setupT3();
    const input: T3TaskInput = { task: 'find files' };
    expect(await fixture.run(t3Tool, input)).toEqual({
      task: 'find files',
      target: { model: 'openai/gpt-6.1-sol', options: [low] },
    });
    expect(fixture.generated[0]?.prompt).toContain('Subagent: unknown');
    expect(fixture.generated[0]?.prompt).toContain('find files');
  });

  test.each([
    { model: 'openai/gpt-6.1-sol' },
    { options: { variant: 'high' } },
    { options: [{ id: 'variant', value: 'high' }] },
    { options: {} },
    { options: [] },
  ])('respects an explicitly pinned model or variant: %j', async (target) => {
    const fixture = await setupT3();
    await expectUnchanged(fixture, t3Task({ target }));
    expect(fixture.logs.at(-1)).toBe('pinned_model');
    expect(fixture.generated).toEqual([]);
  });

  test.each([
    { providerInstanceId: 'claudeAgent' },
    { providerInstanceId: 'opencode' },
    { driverKind: 'claudeAgent' },
    { environmentId: 'another-machine' },
    { projectId: 'another-project' },
  ])('leaves explicitly selected providers and locations unchanged: %j', async (target) => {
    const fixture = await setupT3();
    await expectUnchanged(fixture, t3Task({ target }));
    expect(fixture.logs.at(-1)).toBe('unsupported_target');
    expect(fixture.generated).toEqual([]);
  });

  test.each([
    'delegate_task',
    'unrelated_delegate_task',
    't3-code_task_status',
    't3-code_t3_thread_send',
    't3-code-544c1eaf-e4af-483b-a4c5-4ea7a38b93dg_delegate_task',
    't3-code-544c1eaf_delegate_task',
    `prefix_${t3Tool}`,
    `${t3Tool}_suffix`,
  ])('does not intercept %s', async (tool) => {
    const fixture = await setupT3();
    const input = t3Task();
    const original = structuredClone(input);
    expect(await fixture.run(tool, input)).toEqual(original);
    expect(fixture.logs).toEqual([]);
    expect(fixture.generated).toEqual([]);
  });

  test.each([
    { task: null },
    { task: 123 },
    { target: null },
    { target: { options: 'high' } },
    { target: { options: [null] } },
    { target: { model: null } },
  ])('fails open for malformed T3 input: %j', async (overrides) => {
    const fixture = await setupT3();
    await expectUnchanged(fixture, t3Task(overrides));
    expect(fixture.logs.at(-1)).toBe('invalid_delegation_input');
    expect(fixture.generated).toEqual([]);
  });

  test('keeps the parent for architecture work', async () => {
    const fixture = await setupT3({
      evaluation: { ...cheapEval, kind: 'architecture', reasoning: 'deep', scope: 'cross_system' },
    });
    await expectUnchanged(fixture, t3Task());
    expect(fixture.logs.at(-1)).toBe('hard_task');
  });

  test('does not apply native agent model pins to T3 roles', async () => {
    const fixture = await setupT3({ agentModel: { providerID: 'openai', id: 'another-model' } });
    expect((await fixture.run(t3Tool, t3Task())).target).toEqual({ model: 'openai/gpt-6.1-sol', options: [low] });
    expect(fixture.agentLookups).toEqual([]);
  });

  test('skips callers with a native parent session', async () => {
    const fixture = await setupT3({
      caller: { parentID: 'root', model: { providerID: 'openai', id: 'gpt-6.1-sol', variant: 'high' } },
    });
    await expectUnchanged(fixture, t3Task());
    expect(fixture.logs.at(-1)).toBe('not_primary_child');
    expect(fixture.generated).toEqual([]);
  });

  test.each([{ sessionFails: true }, { modelsFail: true }, { generateFails: true }])(
    'leaves T3 input unchanged on routing failure: %j',
    async (setup) => {
      const fixture = await setupT3(setup);
      await expectUnchanged(fixture, t3Task());
      expect(fixture.logs.length).toBeGreaterThan(0);
    },
  );

  test('leaves T3 input unchanged when evaluator is disabled', async () => {
    const fixture = await setupT3({ options: { evaluator: 'none' } });
    await expectUnchanged(fixture, t3Task());
    expect(fixture.logs.at(-1)).toBe('evaluator_disabled');
    expect(fixture.generated).toEqual([]);
  });

  test('validates parent-chosen T3 models and strips invalid targets', async () => {
    const fixture = await setupT3();

    await expectUnchanged(
      fixture,
      t3Task({ target: { model: 'openai/gpt-6.1-sol', options: [{ id: 'variant', value: 'high' }] } }),
    );
    expect(fixture.logs.at(-1)).toBe('parent_kept');

    await expectUnchanged(fixture, t3Task({ target: { model: 'openai/gpt-6.1-sol', options: [low] } }));
    expect(fixture.logs.at(-1)).toBe('parent_downgraded');

    // Strips invalid model + variant when no other target fields remain.
    expect(await fixture.run(t3Tool, t3Task({ target: { model: 'openai/nonexistent', options: [low] } }))).toEqual(
      t3Task(),
    );
    expect(fixture.logs.at(-1)).toBe('invalid_parent_model');

    // Preserves non-variant options (array form) and other target fields when stripping invalid model.
    expect(
      await fixture.run(
        t3Tool,
        t3Task({ target: { driverKind: 'opencode', model: 'openai/nonexistent', options: [plan, low] } }),
      ),
    ).toEqual(t3Task({ target: { driverKind: 'opencode', options: [plan] } }));
    expect(fixture.logs.at(-1)).toBe('invalid_parent_model');

    // Preserves non-variant options (record form) when stripping invalid model.
    expect(
      await fixture.run(
        t3Tool,
        t3Task({ target: { model: 'openai/nonexistent', options: { agent: 'plan', variant: 'low' } } }),
      ),
    ).toEqual(t3Task({ target: { options: { agent: 'plan' } } }));
    expect(fixture.logs.at(-1)).toBe('invalid_parent_model');
    expect(fixture.generated).toEqual([]);
  });

  test('skips fallback evaluator on T3 when mode is parent and model is omitted', async () => {
    const fixture = await setupT3({ options: { mode: 'parent' } });
    await expectUnchanged(fixture, t3Task());
    expect(fixture.logs.at(-1)).toBe('parent_omitted');
    expect(fixture.generated).toEqual([]);
  });
});

import { describe, expect, test } from 'bun:test';

import {
  buildRoutingInstruction,
  classifyParentModel,
  INSTRUCTION_KEY,
  ParentChoiceKind,
  parseModelSpec,
  sameModelRef,
} from '../src/instructions';
import type { EnabledModel, LadderRung, ModelRef } from '../src/routing/types';

const parent: ModelRef = { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' };

const ladder: ReadonlyArray<LadderRung> = [
  {
    ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'low' },
    tier: 'lookup',
    costRatio: 0.08,
    label: 'openai/gpt-6-luna#low',
  },
  {
    ref: { providerID: 'openai', modelID: 'gpt-6.1-terra', variant: 'low' },
    tier: 'bounded',
    costRatio: 0.35,
    label: 'openai/gpt-6.1-terra#low',
  },
  {
    ref: { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' },
    tier: 'focused',
    costRatio: 1,
    label: 'openai/gpt-6.1-sol#low',
  },
];

const catalog: ReadonlyArray<EnabledModel> = [
  { providerID: 'openai', modelID: 'gpt-6.1-sol', variants: new Set(['low', 'high']) },
  { providerID: 'openai', modelID: 'gpt-6-luna', variants: new Set(['low']) },
  { providerID: 'openai', modelID: 'gpt-6.1-terra', variants: new Set(['low']) },
  { providerID: 'anthropic', modelID: 'claude-sonnet-5-5', variants: new Set(['low', 'high']) },
];

describe('buildRoutingInstruction', () => {
  test('renders capability-labeled rungs and the parent option', () => {
    expect(INSTRUCTION_KEY).toBe('subagent-router');
    const text = buildRoutingInstruction(parent, ladder);
    expect(text).toContain('`openai/gpt-6-luna#low` (lookup):');
    expect(text).toContain('`openai/gpt-6.1-terra#low` (bounded):');
    expect(text).toContain('`openai/gpt-6.1-terra#low` (bounded): read-only research across files or repositories');
    expect(text).toContain('`openai/gpt-6.1-sol#low` (focused):');
    expect(text).toContain('`openai/gpt-6.1-sol#high` (parent):');
    expect(text).toContain('Prefer a cheaper rung over `focused` for read-only research.');
    expect(text).toContain('Always specify the model');
  });

  test('formats parent without variant when unset', () => {
    const text = buildRoutingInstruction({ providerID: 'openai', modelID: 'gpt-6.1-sol' }, ladder.slice(0, 1));
    expect(text).toContain('`openai/gpt-6.1-sol` (parent):');
  });
});

describe('parseModelSpec', () => {
  test('parses provider/model and provider/model#variant specs', () => {
    expect(parseModelSpec('openai/gpt-6-luna')).toEqual({ providerID: 'openai', modelID: 'gpt-6-luna' });
    expect(parseModelSpec('openai/gpt-6-luna#low')).toEqual({
      providerID: 'openai',
      modelID: 'gpt-6-luna',
      variant: 'low',
    });
    expect(parseModelSpec('openrouter/anthropic/claude-haiku-5.5#low')).toEqual({
      providerID: 'openrouter',
      modelID: 'anthropic/claude-haiku-5.5',
      variant: 'low',
    });
    expect(parseModelSpec('  openai/gpt-6-luna#low  ')).toEqual({
      providerID: 'openai',
      modelID: 'gpt-6-luna',
      variant: 'low',
    });
  });

  test.each([
    '',
    '   ',
    'gpt-6-luna',
    '/gpt-6-luna',
    'openai/',
    'openai/#low',
    'openai/gpt-6#',
    'openai/gpt-6#a#b',
    'openai/gpt 6',
  ])('rejects malformed spec %j', (raw) => {
    expect(parseModelSpec(raw)).toBeUndefined();
  });
});

describe('sameModelRef', () => {
  test('compares provider, model, and variant', () => {
    expect(sameModelRef(parent, { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'high' })).toBeTrue();
    expect(sameModelRef(parent, { providerID: 'openai', modelID: 'gpt-6.1-sol', variant: 'low' })).toBeFalse();
    expect(sameModelRef(parent, { providerID: 'openai', modelID: 'gpt-6.1-sol' })).toBeFalse();
  });
});

describe('classifyParentModel', () => {
  test('classifies omitted, kept_parent, downgraded, pinned, and invalid choices', () => {
    expect(classifyParentModel(undefined, parent, ladder, catalog)).toEqual({ kind: ParentChoiceKind.omitted });
    expect(classifyParentModel('openai/gpt-6.1-sol#high', parent, ladder, catalog)).toEqual({
      kind: ParentChoiceKind.keptParent,
      ref: parent,
    });
    expect(classifyParentModel('openai/gpt-6-luna#low', parent, ladder, catalog)).toEqual({
      kind: ParentChoiceKind.downgraded,
      rung: ladder[0]!,
    });
    expect(classifyParentModel('anthropic/claude-sonnet-5-5', parent, ladder, catalog)).toEqual({
      kind: ParentChoiceKind.pinned,
      ref: { providerID: 'anthropic', modelID: 'claude-sonnet-5-5' },
    });
    expect(classifyParentModel('openai/gpt-6.1-sol', parent, ladder, catalog)).toEqual({
      kind: ParentChoiceKind.pinned,
      ref: { providerID: 'openai', modelID: 'gpt-6.1-sol' },
    });
    expect(classifyParentModel('openai/does-not-exist', parent, ladder, catalog)).toEqual({
      kind: ParentChoiceKind.invalid,
      raw: 'openai/does-not-exist',
    });
    expect(classifyParentModel('not-a-model-spec', parent, ladder, catalog)).toEqual({
      kind: ParentChoiceKind.invalid,
      raw: 'not-a-model-spec',
    });
    expect(classifyParentModel('openai/does-not-exist', parent, ladder, [])).toEqual({
      kind: ParentChoiceKind.invalid,
      raw: 'openai/does-not-exist',
    });
    expect(classifyParentModel('openai/does-not-exist', parent, ladder, undefined)).toEqual({
      kind: ParentChoiceKind.pinned,
      ref: { providerID: 'openai', modelID: 'does-not-exist' },
    });

    // Previously advertised rung remains downgraded after a variant refresh or catalog removal so execute.before uses parent fallback.
    const refreshedLadder: ReadonlyArray<LadderRung> = [
      {
        ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'none' },
        tier: 'lookup',
        costRatio: 0.08,
        label: 'openai/gpt-6-luna#none',
      },
    ];
    expect(classifyParentModel('openai/gpt-6-luna#low', parent, refreshedLadder, catalog, ladder)).toEqual({
      kind: ParentChoiceKind.downgraded,
      rung: ladder[0]!,
    });
    expect(classifyParentModel('openai/gpt-6-luna#low', parent, refreshedLadder, [], ladder)).toEqual({
      kind: ParentChoiceKind.downgraded,
      rung: ladder[0]!,
    });
    expect(classifyParentModel('openai/unadvertised-removed', parent, refreshedLadder, [], ladder)).toEqual({
      kind: ParentChoiceKind.invalid,
      raw: 'openai/unadvertised-removed',
    });
    expect(classifyParentModel('anthropic/claude-sonnet-5-5', parent, refreshedLadder, catalog, ladder)).toEqual({
      kind: ParentChoiceKind.pinned,
      ref: { providerID: 'anthropic', modelID: 'claude-sonnet-5-5' },
    });
  });
});

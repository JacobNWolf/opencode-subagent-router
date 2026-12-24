import { describe, expect, test } from 'bun:test';

import { Model } from '@opencode/plugin/effect';
import { Effect } from 'effect';

import {
  buildEvalPrompt,
  EVAL_KINDS,
  EVAL_REASONING,
  EVAL_SCOPES,
  evaluateWithModel,
  predictTaskTier,
  selectEvaluator,
  selectRungForTier,
  verdictFromEval,
} from '../src/evaluate';
import type { EvalResult, GenerateText } from '../src/evaluate';
import type { LadderRung, ModelRef } from '../src/routing/types';

const fencedResponse: GenerateText = () =>
  Effect.succeed({
    text: '```json\n{"kind":"diagnosis","scope":"cross_system","reasoning":"deep","edits":false,"confidence":0.92}\n```',
  });
const failingGenerate: GenerateText = () => Effect.fail(new Error('provider down'));
const stalledGenerate: GenerateText = () => Effect.never;

const ladder: ReadonlyArray<LadderRung> = [
  {
    ref: { providerID: 'openai', modelID: 'gpt-6-luna', variant: 'none' },
    tier: 'lookup',
    costRatio: 0.08,
    label: 'openai/gpt-6-luna#none',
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

const evalResult = (overrides: Partial<EvalResult> = {}): EvalResult => ({
  kind: 'search',
  scope: 'single_file',
  reasoning: 'mechanical',
  edits: false,
  confidence: 0.9,
  ...overrides,
});

describe('selectEvaluator', () => {
  test('selects lowest rung, none, or an explicit ModelRef', () => {
    expect(selectEvaluator('lowest', ladder)).toEqual(ladder[0]?.ref);
    expect(selectEvaluator('lowest', [])).toBeUndefined();
    expect(selectEvaluator('none', ladder)).toBeUndefined();

    const explicit: ModelRef = { providerID: 'anthropic', modelID: 'claude-haiku-5-5', variant: 'low' };
    expect(selectEvaluator(explicit, ladder)).toEqual(explicit);
  });
});

describe('buildEvalPrompt', () => {
  test('formats structured attributes, subagent, and truncates long prompts without coupling to model names', () => {
    const prompt = buildEvalPrompt({ agent: 'explore', prompt: 'x'.repeat(2100) });

    expect(prompt).toContain('Do not choose a model.');
    for (const kind of EVAL_KINDS) {
      expect(prompt).toContain(`"${kind}"`);
    }
    for (const scope of EVAL_SCOPES) {
      expect(prompt).toContain(`"${scope}"`);
    }
    for (const level of EVAL_REASONING) {
      expect(prompt).toContain(`"${level}"`);
    }
    expect(prompt).toContain('Subagent: explore');
    expect(prompt).toContain(`Prompt:\n${'x'.repeat(2000)}`);
    expect(prompt).not.toContain('x'.repeat(2001));
  });

  test('defaults missing subagent name to unknown', () => {
    const prompt = buildEvalPrompt({ prompt: 'find files' });
    expect(prompt).toContain('Subagent: unknown');
  });
});

describe('evaluateWithModel', () => {
  test('calls generateText with the evaluator Model.Ref and decodes structured attribute JSON', async () => {
    const calls: Array<Parameters<GenerateText>[0]> = [];
    const generateText: GenerateText = (input) => {
      calls.push(input);
      return Effect.succeed({
        text: '{"kind":"implementation","scope":"single_file","reasoning":"moderate","edits":true,"confidence":0.85}',
      });
    };

    const result = await Effect.runPromise(
      evaluateWithModel(generateText, {
        evaluator: ladder[0]!.ref,
        task: { agent: 'general', prompt: 'add unit test' },
        timeoutMs: 1000,
      }),
    );

    expect(result).toEqual({
      kind: 'implementation',
      scope: 'single_file',
      reasoning: 'moderate',
      edits: true,
      confidence: 0.85,
    });
    expect(calls).toHaveLength(1);
    expect(calls[0]?.model).toEqual(Model.Ref.parse('openai/gpt-6-luna#none'));
    expect(calls[0]?.prompt).toContain('add unit test');
  });

  test('extracts a JSON object wrapped in prose or markdown code fences', async () => {
    const result = await Effect.runPromise(
      evaluateWithModel(fencedResponse, {
        evaluator: { providerID: 'openai', modelID: 'gpt-6-luna' },
        task: { prompt: 'debug race condition' },
        timeoutMs: 1000,
      }),
    );

    expect(result).toEqual({
      kind: 'diagnosis',
      scope: 'cross_system',
      reasoning: 'deep',
      edits: false,
      confidence: 0.92,
    });
  });

  test('returns EvalTransportError when generateText fails', async () => {
    const error = await Effect.runPromise(
      Effect.flip(
        evaluateWithModel(failingGenerate, {
          evaluator: ladder[0]!.ref,
          task: { prompt: 'find files' },
          timeoutMs: 1000,
        }),
      ),
    );

    expect(error._tag).toBe('EvalTransportError');
  });

  test('returns EvalParseError for invalid JSON or schema violations', async () => {
    const invalidPayloads = [
      'not json at all',
      '{broken',
      '{}',
      JSON.stringify({ kind: 'search', scope: 'global', reasoning: 'mechanical', edits: false, confidence: 0.9 }),
      JSON.stringify({ kind: 'search', scope: 'single_file', reasoning: 'extreme', edits: false, confidence: 0.9 }),
      JSON.stringify({ kind: 'search', scope: 'single_file', reasoning: 'mechanical', edits: 'no', confidence: 0.9 }),
      JSON.stringify({ kind: 'search', scope: 'single_file', reasoning: 'mechanical', edits: false, confidence: 1.5 }),
      JSON.stringify({ kind: 'search', scope: 'single_file', reasoning: 'mechanical', edits: false, confidence: -0.1 }),
      JSON.stringify({ kind: 'unknown', scope: 'single_file', reasoning: 'mechanical', edits: false, confidence: 0.9 }),
    ];

    for (const text of invalidPayloads) {
      const error = await Effect.runPromise(
        Effect.flip(
          evaluateWithModel(() => Effect.succeed({ text }), {
            evaluator: ladder[0]!.ref,
            task: { prompt: 'find files' },
            timeoutMs: 1000,
          }),
        ),
      );

      expect(error._tag).toBe('EvalParseError');
    }
  });

  test('returns OperationTimeoutError when generateText exceeds timeoutMs', async () => {
    const error = await Effect.runPromise(
      Effect.flip(
        evaluateWithModel(stalledGenerate, {
          evaluator: ladder[0]!.ref,
          task: { prompt: 'find files' },
          timeoutMs: 10,
        }),
      ),
    );

    expect(error._tag).toBe('OperationTimeoutError');
    expect(error).toMatchObject({ operation: 'evaluator_request', timeoutMs: 10 });
  });
});

describe('predictTaskTier, selectRungForTier, and verdictFromEval', () => {
  test('keeps low-confidence tasks and hard tasks on parent', () => {
    expect(verdictFromEval(evalResult({ confidence: 0.59 }), ladder)).toEqual({
      action: 'keep',
      reason: 'low_confidence',
    });
    expect(verdictFromEval(evalResult({ confidence: 0.75 }), ladder, 0.8)).toEqual({
      action: 'keep',
      reason: 'low_confidence',
    });
    expect(verdictFromEval(evalResult({ kind: 'architecture' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
    expect(verdictFromEval(evalResult({ kind: 'diagnosis' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
    expect(verdictFromEval(evalResult({ reasoning: 'deep' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
    expect(verdictFromEval(evalResult({ scope: 'cross_system' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
  });

  test('maps structured attributes deterministically to lookup, bounded, and focused tiers', () => {
    expect(
      predictTaskTier(evalResult({ kind: 'search', scope: 'single_file', reasoning: 'mechanical', edits: false })),
    ).toEqual({
      tier: 'lookup',
      reason: 'cheap_task',
    });
    expect(
      predictTaskTier(evalResult({ kind: 'mechanical', scope: 'single_file', reasoning: 'mechanical', edits: true })),
    ).toEqual({
      tier: 'lookup',
      reason: 'cheap_task',
    });
    expect(
      predictTaskTier(evalResult({ kind: 'research', scope: 'multi_file', reasoning: 'moderate', edits: false })),
    ).toEqual({
      tier: 'bounded',
      reason: 'cheap_task',
    });
    expect(
      predictTaskTier(evalResult({ kind: 'implementation', scope: 'single_file', reasoning: 'moderate', edits: true })),
    ).toEqual({
      tier: 'bounded',
      reason: 'cheap_task',
    });
    expect(
      predictTaskTier(evalResult({ kind: 'implementation', scope: 'multi_file', reasoning: 'moderate', edits: true })),
    ).toEqual({
      tier: 'focused',
      reason: 'cheap_task',
    });

    expect(verdictFromEval(evalResult(), ladder)).toEqual({
      action: 'downgrade',
      reason: 'cheap_task',
      rung: ladder[0]!,
      index: 0,
      predictedTier: 'lookup',
    });
    expect(
      verdictFromEval(evalResult({ kind: 'review', scope: 'multi_file', reasoning: 'moderate', edits: false }), ladder),
    ).toEqual({
      action: 'downgrade',
      reason: 'cheap_task',
      rung: ladder[1]!,
      index: 1,
      predictedTier: 'bounded',
    });
    expect(
      verdictFromEval(
        evalResult({ kind: 'implementation', scope: 'multi_file', reasoning: 'moderate', edits: true }),
        ladder,
      ),
    ).toEqual({
      action: 'downgrade',
      reason: 'cheap_task',
      rung: ladder[2]!,
      index: 2,
      predictedTier: 'focused',
    });
  });

  test('falls back strictly upward when a predicted tier is absent from the ladder', () => {
    const lookupAndFocused = [ladder[0]!, ladder[2]!];
    const boundedOnly = [ladder[1]!];

    // bounded predicted on [lookup, focused] -> steps UP to focused (never down to lookup).
    expect(selectRungForTier('bounded', lookupAndFocused)).toEqual({ rung: ladder[2]!, index: 1 });
    // lookup predicted on [bounded] -> steps UP to bounded.
    expect(selectRungForTier('lookup', boundedOnly)).toEqual({ rung: ladder[1]!, index: 0 });
    // focused predicted on [bounded] -> no_matching_tier (keeps parent, never drops down to bounded).
    expect(
      verdictFromEval(
        evalResult({ kind: 'implementation', scope: 'multi_file', reasoning: 'moderate', edits: true }),
        boundedOnly,
      ),
    ).toEqual({
      action: 'keep',
      reason: 'no_matching_tier',
    });
  });
});

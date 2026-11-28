import { describe, expect, test } from 'bun:test';

import { Model } from '@opencode/plugin/effect';
import { Effect } from 'effect';

import { buildEvalPrompt, EVAL_KINDS, evaluateWithModel, selectEvaluator, verdictFromEval } from '../src/evaluate';
import type { EvalResult, GenerateText } from '../src/evaluate';
import type { LadderRung, ModelRef } from '../src/routing/types';

const fencedResponse: GenerateText = () =>
  Effect.succeed({
    text: '```json\n{"choice": "keep", "confidence": 0.92, "kind": "diagnosis"}\n```',
  });
const failingGenerate: GenerateText = () => Effect.fail(new Error('provider down'));
const stalledGenerate: GenerateText = () => Effect.never;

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

const evalResult = (overrides: Partial<EvalResult> = {}): EvalResult => ({
  choice: 0,
  confidence: 0.9,
  kind: 'search',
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
  test('formats parent, indexed ladder rungs, subagent, and truncates long prompts', () => {
    const prompt = buildEvalPrompt(parent, ladder, { agent: 'explore', prompt: 'x'.repeat(2100) });

    expect(prompt).toContain('Parent model: openai/gpt-6.1-sol#high');
    expect(prompt).toContain('  0: openai/gpt-6-luna#low (lookup)');
    expect(prompt).toContain('  1: openai/gpt-6.1-terra#low (bounded)');
    expect(prompt).toContain('  2: openai/gpt-6.1-sol#low (focused)');
    expect(prompt).toContain(
      '"kind": <"search"|"research"|"mechanical"|"review"|"implementation"|"architecture"|"diagnosis">',
    );
    expect(prompt).toContain('Subagent: explore');
    expect(prompt).toContain(`Prompt:\n${'x'.repeat(2000)}`);
    expect(prompt).not.toContain('x'.repeat(2001));
  });

  test('defaults missing subagent name to unknown and omits absent variant', () => {
    const prompt = buildEvalPrompt({ providerID: 'openai', modelID: 'gpt-6.1-sol' }, ladder, {
      prompt: 'find files',
    });

    expect(prompt).toContain('Parent model: openai/gpt-6.1-sol\n');
    expect(prompt).toContain('Subagent: unknown');
  });
});

describe('evaluateWithModel', () => {
  test('calls generateText with the evaluator Model.Ref and decodes JSON responses', async () => {
    const calls: Array<Parameters<GenerateText>[0]> = [];
    const generateText: GenerateText = (input) => {
      calls.push(input);
      return Effect.succeed({ text: '{"choice":1,"confidence":0.85,"kind":"implementation"}' });
    };

    const result = await Effect.runPromise(
      evaluateWithModel(generateText, {
        evaluator: ladder[0]!.ref,
        parent,
        ladder,
        task: { agent: 'general', prompt: 'add unit test' },
        timeoutMs: 1000,
      }),
    );

    expect(result).toEqual({ choice: 1, confidence: 0.85, kind: 'implementation' });
    expect(calls).toHaveLength(1);
    expect(calls[0]?.model).toEqual(Model.Ref.parse('openai/gpt-6-luna#low'));
    expect(calls[0]?.prompt).toContain('add unit test');
  });

  test('extracts a JSON object wrapped in prose or markdown code fences', async () => {
    const result = await Effect.runPromise(
      evaluateWithModel(fencedResponse, {
        evaluator: { providerID: 'openai', modelID: 'gpt-6-luna' },
        parent,
        ladder,
        task: { prompt: 'debug race condition' },
        timeoutMs: 1000,
      }),
    );

    expect(result).toEqual({ choice: 'keep', confidence: 0.92, kind: 'diagnosis' });
  });

  test('returns EvalTransportError when generateText fails', async () => {
    const error = await Effect.runPromise(
      Effect.flip(
        evaluateWithModel(failingGenerate, {
          evaluator: ladder[0]!.ref,
          parent,
          ladder,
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
      JSON.stringify({ choice: -1, confidence: 0.9, kind: 'search' }),
      JSON.stringify({ choice: 0.5, confidence: 0.9, kind: 'search' }),
      JSON.stringify({ choice: 'fast', confidence: 0.9, kind: 'search' }),
      JSON.stringify({ choice: 0, confidence: 1.5, kind: 'search' }),
      JSON.stringify({ choice: 0, confidence: -0.1, kind: 'search' }),
      JSON.stringify({ choice: 0, confidence: 0.9, kind: 'unknown' }),
    ];

    for (const text of invalidPayloads) {
      const error = await Effect.runPromise(
        Effect.flip(
          evaluateWithModel(() => Effect.succeed({ text }), {
            evaluator: ladder[0]!.ref,
            parent,
            ladder,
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
          parent,
          ladder,
          task: { prompt: 'find files' },
          timeoutMs: 10,
        }),
      ),
    );

    expect(error._tag).toBe('OperationTimeoutError');
    expect(error).toMatchObject({ operation: 'evaluator_request', timeoutMs: 10 });
  });
});

describe('verdictFromEval', () => {
  test('keeps low-confidence tasks', () => {
    expect(verdictFromEval(evalResult({ confidence: 0.59 }), ladder)).toEqual({
      action: 'keep',
      reason: 'low_confidence',
    });
    expect(verdictFromEval(evalResult({ confidence: 0.75 }), ladder, 0.8)).toEqual({
      action: 'keep',
      reason: 'low_confidence',
    });
  });

  test('keeps tasks when choice is keep or kind is architecture/diagnosis', () => {
    expect(verdictFromEval(evalResult({ choice: 'keep' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
    expect(verdictFromEval(evalResult({ choice: 0, kind: 'architecture' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
    expect(verdictFromEval(evalResult({ choice: 1, kind: 'diagnosis' }), ladder)).toEqual({
      action: 'keep',
      reason: 'hard_task',
    });
  });

  test('keeps tasks when choice index is out of bounds', () => {
    expect(verdictFromEval(evalResult({ choice: 3 }), ladder)).toEqual({
      action: 'keep',
      reason: 'invalid_rung',
    });
  });

  test('downgrades confident non-hard tasks to the chosen rung', () => {
    for (const kind of EVAL_KINDS) {
      if (kind === 'architecture' || kind === 'diagnosis') {
        continue;
      }
      expect(verdictFromEval(evalResult({ choice: 1, confidence: 0.6, kind }), ladder)).toEqual({
        action: 'downgrade',
        reason: 'cheap_task',
        rung: ladder[1]!,
        index: 1,
      });
    }
  });
});

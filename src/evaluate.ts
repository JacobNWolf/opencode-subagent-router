import { Model, Provider } from '@opencode/plugin/effect';
import { Effect, Iterable, Match, Option, Schema } from 'effect';

import { compact } from './compact';
import { withOperationTimeout } from './errors';
import type { OperationTimeoutError } from './errors';
import type { LadderRung, ModelRef, RungTier } from './routing/types';
import type { EvaluatorConfig } from './runtime';

export const EVAL_KINDS = [
  'search',
  'research',
  'mechanical',
  'review',
  'implementation',
  'architecture',
  'diagnosis',
] as const;

export const EVAL_SCOPES = ['single_file', 'multi_file', 'cross_system'] as const;
export const EVAL_REASONING = ['mechanical', 'moderate', 'deep'] as const;

const EvalResponseSchema = Schema.Struct({
  kind: Schema.Literals(EVAL_KINDS),
  scope: Schema.Literals(EVAL_SCOPES),
  reasoning: Schema.Literals(EVAL_REASONING),
  edits: Schema.Boolean,
  confidence: Schema.Finite.check(Schema.isBetween({ minimum: 0, maximum: 1 })),
});

const EvalResponseJsonSchema = Schema.fromJsonString(EvalResponseSchema);

export type EvalResult = typeof EvalResponseSchema.Type;
export type PredictedTier = RungTier | 'parent';

const EvalTransportErrorSchema = Schema.TaggedStruct('EvalTransportError', {
  cause: Schema.Unknown,
});

export type EvalTransportError = typeof EvalTransportErrorSchema.Type;

export const evalTransportError = (cause: unknown): EvalTransportError => EvalTransportErrorSchema.make({ cause });

const EvalParseErrorSchema = Schema.TaggedStruct('EvalParseError', {
  text: Schema.String,
  cause: Schema.Unknown,
});

export type EvalParseError = typeof EvalParseErrorSchema.Type;

const evalParseError = (text: string, cause: unknown): EvalParseError => EvalParseErrorSchema.make({ text, cause });

export type EvalError = EvalTransportError | EvalParseError | OperationTimeoutError;

export type GenerateText = (input: {
  readonly prompt: string;
  readonly model?: Model.Ref | undefined;
}) => Effect.Effect<{ readonly text: string }, unknown>;

export type EvalVerdict =
  | { readonly action: 'keep'; readonly reason: 'low_confidence' | 'hard_task' | 'no_matching_tier' }
  | {
      readonly action: 'downgrade';
      readonly reason: 'cheap_task';
      readonly rung: LadderRung;
      readonly index: number;
      readonly predictedTier: RungTier;
    };

const HARD_KINDS: ReadonlySet<EvalResult['kind']> = new Set(['architecture', 'diagnosis']);

const UPWARD_TIERS: Record<RungTier, ReadonlyArray<RungTier>> = {
  lookup: ['lookup', 'bounded', 'focused'],
  bounded: ['bounded', 'focused'],
  focused: ['focused'],
};

export function selectEvaluator(config: EvaluatorConfig, ladder: ReadonlyArray<LadderRung>): ModelRef | undefined {
  return Match.value(config).pipe(
    Match.when('none', () => undefined),
    Match.when('lowest', () => ladder[0]?.ref),
    Match.orElse((ref) => ref),
  );
}

export function buildEvalPrompt(task: { readonly agent?: string | undefined; readonly prompt: string }): string {
  return [
    'Classify this coding-agent subagent task by its attributes. Do not choose a model.',
    '',
    'Attributes:',
    `- "kind": ${EVAL_KINDS.map((kind) => `"${kind}"`).join(' | ')}`,
    `- "scope": ${EVAL_SCOPES.map((scope) => `"${scope}"`).join(' | ')}`,
    `- "reasoning": ${EVAL_REASONING.map((level) => `"${level}"`).join(' | ')}`,
    '- "edits": true if the task modifies code or files, false if read-only',
    '- "confidence": number from 0 to 1',
    '',
    'Guidelines:',
    '- Use "deep" reasoning or "cross_system" scope for architecture, subtle root-cause debugging, race conditions, or security.',
    '- Use "mechanical" reasoning and "single_file" scope only for simple search, lookup, summarizing, or straightforward local edits.',
    '- Reply with ONLY a JSON object: {"kind": ..., "scope": ..., "reasoning": ..., "edits": ..., "confidence": ...}.',
    '',
    `Subagent: ${task.agent ?? 'unknown'}`,
    `Prompt:\n${task.prompt.slice(0, 2000)}`,
  ].join('\n');
}

function extractJsonObject(text: string): string {
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  return start >= 0 && end > start ? text.slice(start, end + 1) : text;
}

function toPluginModelRef(ref: ModelRef): Model.Ref {
  return compact({
    providerID: Provider.ID.make(ref.providerID),
    id: Model.ID.make(ref.modelID),
    variant: ref.variant === undefined ? undefined : Model.VariantID.make(ref.variant),
  });
}

export function evaluateWithModel(
  generateText: GenerateText,
  input: {
    readonly evaluator: ModelRef;
    readonly task: { readonly agent?: string | undefined; readonly prompt: string };
    readonly timeoutMs: number;
  },
): Effect.Effect<EvalResult, EvalError> {
  const call = generateText({
    model: toPluginModelRef(input.evaluator),
    prompt: buildEvalPrompt(input.task),
  }).pipe(
    Effect.mapError(evalTransportError),
    Effect.flatMap(({ text }) =>
      Schema.decodeUnknownEffect(EvalResponseJsonSchema)(extractJsonObject(text)).pipe(
        Effect.mapError((cause) => evalParseError(text, cause)),
      ),
    ),
  );

  return withOperationTimeout(call, 'evaluator_request', input.timeoutMs);
}

export function predictTaskTier(
  result: EvalResult,
  confidenceMin = 0.6,
):
  | { readonly tier: 'parent'; readonly reason: 'low_confidence' | 'hard_task' }
  | { readonly tier: RungTier; readonly reason: 'cheap_task' } {
  if (result.confidence < confidenceMin) {
    return { tier: 'parent', reason: 'low_confidence' };
  }
  if (HARD_KINDS.has(result.kind) || result.reasoning === 'deep' || result.scope === 'cross_system') {
    return { tier: 'parent', reason: 'hard_task' };
  }
  if (
    result.reasoning === 'mechanical' &&
    result.scope === 'single_file' &&
    (!result.edits || result.kind === 'mechanical')
  ) {
    return { tier: 'lookup', reason: 'cheap_task' };
  }
  if (result.edits && result.scope === 'multi_file' && result.reasoning === 'moderate') {
    return { tier: 'focused', reason: 'cheap_task' };
  }
  return { tier: 'bounded', reason: 'cheap_task' };
}

export function selectRungForTier(
  tier: RungTier,
  ladder: ReadonlyArray<LadderRung>,
): { readonly rung: LadderRung; readonly index: number } | undefined {
  for (const candidateTier of UPWARD_TIERS[tier]) {
    const match = Iterable.findFirst(ladder.entries(), ([, rung]) => rung.tier === candidateTier).pipe(
      Option.map(([index, rung]) => ({ rung, index })),
      Option.getOrUndefined,
    );
    if (match) {
      return match;
    }
  }
  return undefined;
}

export function verdictFromEval(
  result: EvalResult,
  ladder: ReadonlyArray<LadderRung>,
  confidenceMin = 0.6,
): EvalVerdict {
  const predicted = predictTaskTier(result, confidenceMin);
  if (predicted.tier === 'parent') {
    return { action: 'keep', reason: predicted.reason };
  }
  const selected = selectRungForTier(predicted.tier, ladder);
  if (!selected) {
    return { action: 'keep', reason: 'no_matching_tier' };
  }
  return {
    action: 'downgrade',
    reason: 'cheap_task',
    rung: selected.rung,
    index: selected.index,
    predictedTier: predicted.tier,
  };
}

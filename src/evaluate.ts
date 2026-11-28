import { Model, Provider } from '@opencode/plugin/effect';
import { Effect, Match, Schema } from 'effect';

import { compact } from './compact';
import { withOperationTimeout } from './errors';
import type { OperationTimeoutError } from './errors';
import { formatModelRef } from './routing/resolve-fast';
import type { LadderRung, ModelRef } from './routing/types';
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

const EvalResponseSchema = Schema.Struct({
  choice: Schema.Union([Schema.Literal('keep'), Schema.Int.check(Schema.isGreaterThanOrEqualTo(0))]),
  confidence: Schema.Finite.check(Schema.isBetween({ minimum: 0, maximum: 1 })),
  kind: Schema.Literals(EVAL_KINDS),
});

const EvalResponseJsonSchema = Schema.fromJsonString(EvalResponseSchema);

export type EvalResult = typeof EvalResponseSchema.Type;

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
  | { readonly action: 'keep'; readonly reason: 'low_confidence' | 'hard_task' | 'invalid_rung' }
  | { readonly action: 'downgrade'; readonly reason: 'cheap_task'; readonly rung: LadderRung; readonly index: number };

const HARD_KINDS: ReadonlySet<EvalResult['kind']> = new Set(['architecture', 'diagnosis']);

export function selectEvaluator(config: EvaluatorConfig, ladder: ReadonlyArray<LadderRung>): ModelRef | undefined {
  return Match.value(config).pipe(
    Match.when('none', () => undefined),
    Match.when('lowest', () => ladder[0]?.ref),
    Match.orElse((ref) => ref),
  );
}

export function buildEvalPrompt(
  parent: ModelRef,
  ladder: ReadonlyArray<LadderRung>,
  task: { readonly agent?: string | undefined; readonly prompt: string },
): string {
  const options = ladder.map((rung, index) => `  ${index}: ${rung.label} (${rung.tier})`).join('\n');

  return [
    'Classify this coding-agent subagent task and choose the cheapest suitable model index, or "keep" for the parent model.',
    `Parent model: ${formatModelRef(parent)}`,
    'Candidate rungs (cheapest first):',
    options,
    '',
    'Rules:',
    '- Prefer "keep" for architecture, subtle root-cause debugging, race conditions, security, or when uncertain.',
    '- Do NOT force complex multi-file research onto rung 0; use a higher rung or "keep" when synthesis is required.',
    `- Reply with ONLY a JSON object: {"choice": <index|"keep">, "confidence": <0..1>, "kind": <${EVAL_KINDS.map((kind) => `"${kind}"`).join('|')}>}`,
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
    readonly parent: ModelRef;
    readonly ladder: ReadonlyArray<LadderRung>;
    readonly task: { readonly agent?: string | undefined; readonly prompt: string };
    readonly timeoutMs: number;
  },
): Effect.Effect<EvalResult, EvalError> {
  const call = generateText({
    model: toPluginModelRef(input.evaluator),
    prompt: buildEvalPrompt(input.parent, input.ladder, input.task),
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

export function verdictFromEval(
  result: EvalResult,
  ladder: ReadonlyArray<LadderRung>,
  confidenceMin = 0.6,
): EvalVerdict {
  if (result.confidence < confidenceMin) {
    return { action: 'keep', reason: 'low_confidence' };
  }
  if (result.choice === 'keep' || HARD_KINDS.has(result.kind)) {
    return { action: 'keep', reason: 'hard_task' };
  }
  const rung = ladder[result.choice];
  if (!rung) {
    return { action: 'keep', reason: 'invalid_rung' };
  }
  return { action: 'downgrade', reason: 'cheap_task', rung, index: result.choice };
}

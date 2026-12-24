import type { Modality, ModelCost } from '@opencode-ai/models';
import type { Model } from '@opencode/schema/model';
import { Option, Schema } from 'effect';
import { compact as compactArray, isPlainObject, partition } from 'es-toolkit';

import { compact } from './compact';
import { parseModelSpec } from './instructions';
import { priceScheduleOf } from './routing/pricing';
import type { EnabledModel, ModelCapabilities, ModelLimits, ModelRef, Route } from './routing/types';

export type RoutingMode = 'hybrid' | 'parent' | 'classifier';

export type EvaluatorConfig = 'lowest' | 'none' | ModelRef;

export type VectorBackend = 'model2vec' | 'ngram';

export type VectorsConfig = {
  readonly enabled: boolean;
  readonly backend: VectorBackend;
  readonly model: string;
};

export const DEFAULT_VECTORS_CONFIG: VectorsConfig = {
  enabled: false,
  backend: 'model2vec',
  model: 'minishlab/potion-base-2M',
};

export const DEFAULT_COST_WEIGHT = 0.25;

export type RouterOptions = {
  readonly mode: RoutingMode;
  readonly evaluator: EvaluatorConfig;
  readonly timeoutMs: number;
  readonly confidenceMin: number;
  readonly costWeight: number;
  readonly routes: ReadonlyArray<Route>;
  readonly telemetry: boolean;
  readonly telemetryPath?: string;
  readonly vectors: VectorsConfig;
};

type SourceModel = {
  readonly id?: string;
  readonly name?: string;
  readonly family?: string;
  readonly release_date?: string;
  readonly status?: string;
  readonly tool_call?: boolean;

  readonly cost?: {
    readonly input?: number;
    readonly output?: number;
    readonly tiers?: ReadonlyArray<{
      readonly input?: number;
      readonly output?: number;
      readonly tier?: { readonly type?: string; readonly size?: number };
    }>;
    readonly context_over_200k?: {
      readonly input?: number;
      readonly output?: number;
    };
    readonly experimentalOver200K?: {
      readonly input?: number;
      readonly output?: number;
    };
  };
  readonly limit?: {
    readonly context?: number | undefined;
    readonly input?: number | undefined;
    readonly output?: number | undefined;
  };
  readonly modalities?: {
    readonly input?: ReadonlyArray<string>;
    readonly output?: ReadonlyArray<string>;
  };
  readonly variants?: Readonly<Record<string, { readonly id: string }>>;
};

const RouteTargetSchema = Schema.Struct({
  model: Schema.String,
  variant: Schema.optionalKey(Schema.String),
});

const RouteSchema = Schema.Struct({
  parent: Schema.Struct({
    model: Schema.String,
    variant: Schema.optionalKey(Schema.Union([Schema.String, Schema.Array(Schema.String)])),
  }),
  fast: Schema.Union([RouteTargetSchema, Schema.NonEmptyArray(RouteTargetSchema)]),
});
const PositiveNumber = Schema.Finite.check(Schema.isGreaterThan(0));
const Probability = Schema.Finite.check(Schema.isBetween({ minimum: 0, maximum: 1 }));
const CostWeight = Schema.Finite.check(Schema.isBetween({ minimum: 0, maximum: 2 }));
const NonEmptyTrimmedString = Schema.String.check(Schema.isTrimmed(), Schema.isNonEmpty());
const ModelRefSchema = Schema.Struct({
  providerID: NonEmptyTrimmedString,
  modelID: NonEmptyTrimmedString,
  variant: Schema.optionalKey(NonEmptyTrimmedString),
});

const RoutingModeSchema = Schema.Literals(['hybrid', 'parent', 'classifier']);
const EvaluatorLiteralSchema = Schema.Literals(['lowest', 'none']);
const decodeMode = Schema.decodeUnknownOption(RoutingModeSchema);
const decodeEvaluatorLiteral = Schema.decodeUnknownOption(EvaluatorLiteralSchema);
const decodeModelRef = Schema.decodeUnknownOption(ModelRefSchema);
const decodeTimeout = Schema.decodeUnknownOption(PositiveNumber);
const decodeConfidence = Schema.decodeUnknownOption(Probability);
const decodeCostWeight = Schema.decodeUnknownOption(CostWeight);
const decodeRoute = Schema.decodeUnknownOption(RouteSchema);
const decodeTelemetry = Schema.decodeUnknownOption(Schema.Boolean);
const decodeTelemetryPath = Schema.decodeUnknownOption(NonEmptyTrimmedString);
const decodeVectorBackend = Schema.decodeUnknownOption(Schema.Literals(['model2vec', 'ngram']));

function parseVectorsConfig(raw: unknown): VectorsConfig {
  if (!isPlainObject(raw)) {
    return DEFAULT_VECTORS_CONFIG;
  }

  return {
    enabled: Option.getOrElse(decodeTelemetry(raw.enabled), () => DEFAULT_VECTORS_CONFIG.enabled),
    backend: Option.getOrElse(decodeVectorBackend(raw.backend), () => DEFAULT_VECTORS_CONFIG.backend),
    model: Option.getOrElse(decodeTelemetryPath(raw.model), () => DEFAULT_VECTORS_CONFIG.model),
  };
}

function decodeEvaluator(raw: unknown): Option.Option<EvaluatorConfig> {
  if (typeof raw === 'string') {
    return Option.orElse(decodeEvaluatorLiteral(raw), () => Option.fromNullishOr(parseModelSpec(raw)));
  }
  return decodeModelRef(raw);
}

export type RawRouterOptions = {
  readonly mode?: unknown;
  readonly evaluator?: unknown;
  readonly timeoutMs?: unknown;
  readonly confidenceMin?: unknown;
  readonly costWeight?: unknown;
  readonly routes?: unknown;
  readonly telemetry?: unknown;
  readonly telemetryPath?: unknown;
  readonly vectors?: unknown;
};

export function parseOptions(options?: RawRouterOptions): RouterOptions {
  const routes = Array.isArray(options?.routes)
    ? compactArray(options.routes.map((route) => Option.getOrUndefined(decodeRoute(route))))
    : [];
  const telemetryPath = Option.getOrUndefined(decodeTelemetryPath(options?.telemetryPath));

  const base: RouterOptions = {
    mode: Option.getOrElse(decodeMode(options?.mode), () => 'hybrid'),
    evaluator: Option.getOrElse(decodeEvaluator(options?.evaluator), () => 'lowest'),
    timeoutMs: Option.getOrElse(decodeTimeout(options?.timeoutMs), () => 3000),
    confidenceMin: Option.getOrElse(decodeConfidence(options?.confidenceMin), () => 0.6),
    costWeight: Option.getOrElse(decodeCostWeight(options?.costWeight), () => DEFAULT_COST_WEIGHT),
    routes,
    telemetry: Option.getOrElse(decodeTelemetry(options?.telemetry), () => true),
    vectors: parseVectorsConfig(options?.vectors),
  };

  return telemetryPath === undefined ? base : { ...base, telemetryPath };
}

const isModality = Schema.is(Schema.Literals(['text', 'audio', 'image', 'video', 'pdf']));

function modalitySet(raw?: ReadonlyArray<string>): ReadonlySet<Modality> | undefined {
  if (!raw) {
    return undefined;
  }

  const items = raw.filter(isModality);
  if (items.length !== raw.length) {
    return undefined;
  }
  return new Set(items);
}

function capabilitiesOf(rawModel: SourceModel): ModelCapabilities | undefined {
  const toolCall = rawModel.tool_call;
  const input = modalitySet(rawModel.modalities?.input);
  const output = modalitySet(rawModel.modalities?.output);

  const malformedModalities =
    (rawModel.modalities?.input !== undefined && input === undefined) ||
    (rawModel.modalities?.output !== undefined && output === undefined);
  if (malformedModalities || (toolCall === undefined && input === undefined && output === undefined)) {
    return undefined;
  }

  return {
    attachment: false,
    reasoning: false,
    toolCall: toolCall ?? false,
    structuredOutput: false,
    input: input ?? new Set(),
    output: output ?? new Set(),
  };
}

function limitsOf(limit: SourceModel['limit']): ModelLimits | undefined {
  if (limit?.context === undefined || limit.output === undefined) {
    return undefined;
  }
  if (!Number.isFinite(limit.context) || !Number.isFinite(limit.output)) {
    return undefined;
  }

  return compact({
    context: limit.context,
    output: limit.output,
    input: limit.input,
  });
}

/** The `Model.Info` fields the router reads from V2's `ctx.model.list()` catalog. */
export type CatalogModel = {
  readonly id: string | Model.Info['id'];
  readonly providerID: string | Model.Info['providerID'];
  readonly modelID?: string | Model.Info['modelID'] | undefined;
  readonly canonical?: string | Model.Info['canonical'] | undefined;
  readonly type?: string | Model.Info['type'] | undefined;
  readonly name?: string | undefined;
  readonly family?: string | Model.Info['family'] | undefined;
  readonly status?: string | undefined;
  readonly enabled?: boolean | undefined;
  readonly time?: { readonly released?: number | undefined } | undefined;
  readonly capabilities?:
    | {
        readonly tools?: boolean | undefined;
        readonly input?: ReadonlyArray<string> | undefined;
        readonly output?: ReadonlyArray<string> | undefined;
      }
    | Model.Info['capabilities']
    | undefined;
  readonly cost?:
    | ReadonlyArray<{
        readonly tier?: { readonly type: 'context'; readonly size: number } | undefined;
        readonly input: number;
        readonly output: number;
      }>
    | Model.Info['cost']
    | undefined;
  readonly limit?: SourceModel['limit'] | Model.Info['limit'] | undefined;
  readonly experimental?:
    | {
        readonly speed?:
          | {
              readonly base: string;
              readonly id: string;
              readonly faster: boolean;
            }
          | undefined;
      }
    | Model.Info['experimental']
    | undefined;
  readonly variants?:
    | ReadonlyArray<{ readonly id: string | Model.Info['variants'][number]['id'] }>
    | Model.Info['variants']
    | undefined;
};

type CostEntry = NonNullable<CatalogModel['cost']>[number];
type TieredCostEntry = CostEntry & { readonly tier: { readonly type: 'context'; readonly size: number } };

function isTieredCost(entry: CostEntry): entry is TieredCostEntry {
  return entry.tier !== undefined;
}

function costOf(cost: CatalogModel['cost']): ModelCost | undefined {
  const [tiers, [base]] = partition(cost ?? [], isTieredCost);
  if (!base) {
    return undefined;
  }

  return compact({
    input: base.input,
    output: base.output,
    tiers: tiers.length > 0 ? tiers.map(({ tier, input, output }) => ({ tier, input, output })) : undefined,
  });
}

function sourceModelOf(model: CatalogModel): SourceModel {
  const released = model.time?.released;
  return compact({
    id: model.modelID,
    name: model.name,
    family: model.family,
    status: model.status,
    release_date: released ? new Date(released).toISOString().slice(0, 10) : undefined,
    tool_call: model.capabilities?.tools,
    modalities: model.capabilities && compact({ input: model.capabilities.input, output: model.capabilities.output }),
    limit: model.limit,
    variants: Object.fromEntries((model.variants ?? []).map((variant) => [variant.id, variant])),
  });
}

/** Normalizes the V2 `ctx.model.list()` catalog for route resolution. */
export function catalogFromModels(models: ReadonlyArray<CatalogModel> | undefined): Array<EnabledModel> {
  return (models ?? [])
    .filter((model) => model.enabled !== false && (model.type === undefined || model.type === 'chat'))
    .map((model) => {
      const rawModel = sourceModelOf(model);
      const cost = priceScheduleOf(costOf(model.cost));

      return compact({
        providerID: model.providerID,
        modelID: model.id,
        sourceID: rawModel.id,
        canonical: model.canonical,
        type: model.type,
        speedBase: model.experimental?.speed?.base,
        name: rawModel.name,
        family: rawModel.family,
        releaseDate: rawModel.release_date,
        status: rawModel.status,
        cost,
        capabilities: capabilitiesOf(rawModel),
        limits: limitsOf(rawModel.limit),
        variants: new Set(Object.keys(rawModel.variants ?? {})),
      }) satisfies EnabledModel;
    });
}

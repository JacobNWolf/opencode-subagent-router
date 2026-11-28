import { readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

import type { Modality } from '@opencode-ai/models';
import type { Model } from '@opencode/schema/model';
import { Effect, Option, Schema } from 'effect';
import { compact as compactArray } from 'es-toolkit';

import { compact } from './compact';
import { tokenPriceOf } from './routing/pricing';
import type { EnabledModel, ModelCapabilities, ModelLimits, Route } from './routing/types';

export type RouterOptions = {
  readonly timeoutMs: number;
  readonly confidenceMin: number;
  readonly routes: ReadonlyArray<Route>;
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
const AuthFileSchema = Schema.fromJsonString(
  Schema.Struct({
    openrouter: Schema.optionalKey(
      Schema.Struct({
        key: Schema.optionalKey(Schema.String),
      }),
    ),
  }),
);

const decodeTimeout = Schema.decodeUnknownOption(PositiveNumber);
const decodeConfidence = Schema.decodeUnknownOption(Probability);
const decodeRoute = Schema.decodeUnknownOption(RouteSchema);

export type RawRouterOptions = {
  readonly timeoutMs?: unknown;
  readonly confidenceMin?: unknown;
  readonly routes?: unknown;
};

export function parseOptions(options?: RawRouterOptions): RouterOptions {
  const routes = Array.isArray(options?.routes)
    ? compactArray(options.routes.map((route) => Option.getOrUndefined(decodeRoute(route))))
    : [];

  return {
    timeoutMs: Option.getOrElse(decodeTimeout(options?.timeoutMs), () => 2000),
    confidenceMin: Option.getOrElse(decodeConfidence(options?.confidenceMin), () => 0.5),
    routes,
  };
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
    | ReadonlyArray<{ readonly tier?: unknown; readonly input: number; readonly output: number }>
    | Model.Info['cost']
    | undefined;
  readonly limit?: SourceModel['limit'] | Model.Info['limit'] | undefined;
  readonly variants?:
    | ReadonlyArray<{ readonly id: string | Model.Info['variants'][number]['id'] }>
    | Model.Info['variants']
    | undefined;
};

function sourceModelOf(model: CatalogModel): SourceModel {
  const released = model.time?.released;
  const base = model.cost?.find((tier) => tier.tier === undefined);
  return compact({
    id: model.modelID,
    name: model.name,
    family: model.family,
    status: model.status,
    release_date: released ? new Date(released).toISOString().slice(0, 10) : undefined,
    tool_call: model.capabilities?.tools,
    modalities: model.capabilities && compact({ input: model.capabilities.input, output: model.capabilities.output }),
    cost: base && { input: base.input, output: base.output },
    limit: model.limit,
    variants: Object.fromEntries((model.variants ?? []).map((variant) => [variant.id, variant])),
  });
}

/** Normalizes the V2 `ctx.model.list()` catalog for route resolution. */
export function catalogFromModels(models: ReadonlyArray<CatalogModel> | undefined): Array<EnabledModel> {
  return (models ?? [])
    .filter((model) => model.enabled !== false)
    .map((model) => {
      const rawModel = sourceModelOf(model);
      const price = tokenPriceOf({
        input: rawModel.cost?.input ?? Number.NaN,
        output: rawModel.cost?.output ?? Number.NaN,
      });

      return compact({
        providerID: model.providerID,
        modelID: model.id,
        sourceID: rawModel.id,
        name: rawModel.name,
        family: rawModel.family,
        releaseDate: rawModel.release_date,
        status: rawModel.status,
        cost: price ? { bands: [{ fromContext: 0, price }] } : undefined,
        capabilities: capabilitiesOf(rawModel),
        limits: limitsOf(rawModel.limit),
        variants: new Set(Object.keys(rawModel.variants ?? {})),
      }) satisfies EnabledModel;
    });
}

const CredentialErrorSchema = Schema.TaggedStruct('CredentialError', {
  path: Schema.String,
  cause: Schema.Unknown,
});

export type CredentialError = typeof CredentialErrorSchema.Type;

const credentialError = (path: string, cause: unknown): CredentialError => CredentialErrorSchema.make({ path, cause });

const readTextFile = (path: string) => readFileSync(path, 'utf8');

function nonEmptyString(value: string | undefined): Option.Option<string> {
  const trimmed = value?.trim();
  if (!trimmed) {
    return Option.none();
  }
  return Option.some(trimmed);
}

export function readOpenCodeOpenRouterKey(
  env: Readonly<Record<string, string | undefined>> = process.env,
  readText: (path: string) => string = readTextFile,
): Effect.Effect<Option.Option<string>, CredentialError> {
  const dataHome = env.XDG_DATA_HOME?.trim() || join(homedir(), '.local', 'share');
  const path = join(dataHome, 'opencode', 'auth.json');

  return Effect.try({
    try: () => readText(path),
    catch: (cause) => credentialError(path, cause),
  }).pipe(
    Effect.flatMap((text) =>
      Schema.decodeUnknownEffect(AuthFileSchema)(text).pipe(Effect.mapError((cause) => credentialError(path, cause))),
    ),
    Effect.map((auth) => nonEmptyString(auth.openrouter?.key)),
  );
}

export function getOpenRouterApiKey(
  env: Readonly<Record<string, string | undefined>> = process.env,
  readText: (path: string) => string = readTextFile,
): Effect.Effect<Option.Option<string>> {
  const direct = nonEmptyString(env.OPENROUTER_API_KEY);
  if (Option.isSome(direct)) {
    return Effect.succeed(direct);
  }

  return readOpenCodeOpenRouterKey(env, readText).pipe(Effect.catch(() => Effect.succeed(Option.none())));
}

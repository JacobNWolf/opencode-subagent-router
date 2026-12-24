import type { Catalog, Modality, ModelMetadata } from '@opencode-ai/models';
import { regex } from 'arkregex';
import { Match } from 'effect';
import { compact, uniq } from 'es-toolkit';

import type { CanonicalIdentity, EnabledModel, ModelRef } from './types';

const nonAlphanumeric = regex('[^a-z0-9]+', 'g');
const trailingDate = regex.as<string>(String.raw`[-_.](?:19|20)\d{2}(?:[-_.]?\d{2}){0,2}$`);
const dottedVersion = regex.as<string, { flags: 'g' }>(String.raw`(\d+)\.(\d+)`, 'g');
const idSeparator = regex('[-_.]');
const majorVersionToken = regex.as<string, { captures: [string]; flags: 'i' }>(String.raw`^(\d+)(?:[a-z]+)?$`, 'i');

export type GenerationKey = {
  readonly lab: string;
  readonly lineage: string;
  readonly major: number;
};

function unique<T>(values: ReadonlyArray<T>): T | undefined {
  if (values.length !== 1) {
    return undefined;
  }
  return values[0];
}

function directCanonicalIDs(model: EnabledModel, catalog: Catalog): Array<string> {
  const keys = [
    `${model.providerID}/${model.modelID}`,
    model.sourceID === undefined ? undefined : `${model.providerID}/${model.sourceID}`,
  ];

  return uniq(keys.filter((key): key is string => key !== undefined && catalog.models[key] !== undefined));
}

function stripRouteSuffix(id: string): string {
  const colon = id.indexOf(':');
  return colon > 0 ? id.slice(0, colon) : id;
}

function prefixedCanonicalIDs(model: EnabledModel, catalog: Catalog): Array<string> {
  const keys = compact([model.modelID, model.sourceID]).map(stripRouteSuffix);

  const exact = uniq(keys.filter((key) => catalog.models[key] !== undefined));
  if (exact.length > 0) {
    return exact;
  }

  return uniq(
    keys.flatMap((key) => {
      const normalized = key.replaceAll(dottedVersion, '$1-$2');
      return catalog.models[normalized] === undefined ? [] : [normalized];
    }),
  );
}

export function normalizedName(value?: string): string | undefined {
  const normalized = value?.trim().toLowerCase().replaceAll(nonAlphanumeric, ' ');

  return normalized || undefined;
}

export function sameFingerprint(enabled: EnabledModel, metadata: ModelMetadata): boolean {
  return (
    normalizedName(enabled.name) === normalizedName(metadata.name) &&
    enabled.family === metadata.family &&
    enabled.releaseDate === metadata.release_date &&
    enabled.limits?.context === metadata.limit?.context
  );
}

function fingerprintCanonicalIDs(model: EnabledModel, catalog: Catalog): Array<string> {
  return Object.values(catalog.models)
    .filter((metadata) => sameFingerprint(model, metadata))
    .map((metadata) => metadata.id);
}

/** Harness providers that serve another provider's models under their own IDs and short display names. */
const UPSTREAM_PROVIDERS = new Map<string, string>([['claude-agent', 'anthropic']]);

export function upstreamProviderOf(providerID: string): string | undefined {
  return UPSTREAM_PROVIDERS.get(providerID);
}

/** Matches `opus` named "Opus 5.5" to `anthropic/claude-opus-5-5` named "Claude Opus 5.5". */
function upstreamCanonicalIDs(model: EnabledModel, catalog: Catalog, upstream: string): Array<string> {
  const direct = uniq(
    [model.modelID, model.sourceID].flatMap((id) => {
      if (id === undefined) {
        return [];
      }
      const key = `${upstream}/${id}`;
      return catalog.models[key] === undefined ? [] : [key];
    }),
  );
  if (direct.length > 0) {
    return direct;
  }

  const name = normalizedName(model.name);
  if (!name) {
    return [];
  }

  return Object.values(catalog.models)
    .filter((metadata) => {
      const candidate = normalizedName(metadata.name);
      return metadata.id.startsWith(`${upstream}/`) && (candidate === name || candidate?.endsWith(` ${name}`));
    })
    .map((metadata) => metadata.id);
}

export function resolveCanonicalID(model: EnabledModel, catalog: Catalog): string | undefined {
  if (model.canonical) {
    if (model.canonical.includes('/')) {
      return model.canonical;
    }

    const canonicalUpstream = unique(upstreamCanonicalIDs(model, catalog, model.canonical));
    if (canonicalUpstream) {
      return canonicalUpstream;
    }
  }

  const upstream = upstreamProviderOf(model.providerID);
  if (upstream) {
    return unique(upstreamCanonicalIDs(model, catalog, upstream));
  }

  const direct = directCanonicalIDs(model, catalog);
  if (direct.length > 0) {
    return unique(direct);
  }

  const prefixed = prefixedCanonicalIDs(model, catalog);
  if (prefixed.length > 0) {
    return unique(prefixed);
  }

  return unique(fingerprintCanonicalIDs(model, catalog));
}

export function labOf(canonicalID: string): string | undefined {
  const separator = canonicalID.indexOf('/');
  if (separator <= 0) {
    return undefined;
  }
  return canonicalID.slice(0, separator);
}

export function lineageOf(family?: string): string | undefined {
  const [lineage] = family?.split('-') ?? [];
  return lineage || undefined;
}

export function stripTrailingDate(value: string): string {
  return value.replace(trailingDate, '');
}

/** Gateway providers whose model IDs follow `<upstream-provider>/<model>[:route]`. */
const GATEWAY_PROVIDERS: ReadonlySet<string> = new Set(['openrouter']);
const gatewayModelID = regex.as<string>(String.raw`^[^/]+/[^/]+$`);

function isGatewayModelID(providerID: string, modelID: string): boolean {
  return GATEWAY_PROVIDERS.has(providerID.toLowerCase()) && gatewayModelID.test(modelID);
}

function normalizeGatewayModelID(modelID: string): string {
  const base = stripRouteSuffix(modelID);
  return base.startsWith('anthropic/') ? base.replaceAll(dottedVersion, '$1-$2') : base;
}

export type ModelIdentityKeys = {
  readonly canonical: string;
  readonly qualified: string;
  readonly resolved: boolean;
};

function withVariant(base: string, variant?: string): string {
  const lower = base.toLowerCase();
  return variant ? `${lower}#${variant.toLowerCase()}` : lower;
}

export function qualifiedModelKey(ref: ModelRef): string {
  return withVariant(`${ref.providerID}/${ref.modelID}`, ref.variant);
}

/**
 * Resolves a provider-qualified `ModelRef` into both its canonical cross-provider key
 * (`<lab>/<model>[#<variant>]`) and its provider-qualified route identity (`<provider>/<model>[#<variant>]`).
 */
export function resolveModelIdentity(
  ref: ModelRef,
  catalog?: ReadonlyArray<EnabledModel>,
  modelsDev?: Catalog,
): ModelIdentityKeys {
  const enabled: EnabledModel = catalog?.find(
    (model) => model.providerID === ref.providerID && model.modelID === ref.modelID,
  ) ?? {
    providerID: ref.providerID,
    modelID: ref.modelID,
    variants: new Set<string>(),
  };

  const resolved = Match.value(modelsDev).pipe(
    Match.when(Match.defined, (metadata) => resolveCanonicalID(enabled, metadata)),
    Match.orElse(() => undefined),
  );

  const canonical = enabled.canonical?.includes('/') ? enabled.canonical : undefined;
  const fallback = isGatewayModelID(ref.providerID, ref.modelID)
    ? normalizeGatewayModelID(ref.modelID)
    : `${ref.providerID}/${ref.modelID}`;

  return {
    canonical: withVariant(stripTrailingDate(resolved ?? canonical ?? fallback), ref.variant),
    qualified: qualifiedModelKey(ref),
    resolved: resolved !== undefined || canonical !== undefined,
  };
}

/**
 * Normalizes a provider-qualified `ModelRef` (e.g. `openrouter/openai/gpt-6-luna#low`, `openai/gpt-6-luna#low`,
 * `claude-agent/haiku#low`, `openrouter/anthropic/claude-haiku-4.5#low`) into a consistent canonical model key
 * (`<lab>/<model>[#<variant>]`) so telemetry and vector escalation match across providers.
 */
export function canonicalModelKey(ref: ModelRef, catalog?: ReadonlyArray<EnabledModel>, modelsDev?: Catalog): string {
  return resolveModelIdentity(ref, catalog, modelsDev).canonical;
}

export function majorGenerationOf(canonicalID: string): number | undefined {
  const modelID = canonicalID.slice(canonicalID.indexOf('/') + 1);
  const tokens = stripTrailingDate(modelID).split(idSeparator);

  for (const token of tokens) {
    const match = majorVersionToken.exec(token);
    if (!match?.[1]) {
      continue;
    }

    const value = Number(match[1]);
    if (Number.isSafeInteger(value)) {
      return value;
    }
  }

  return undefined;
}

export function generationKeyOf(canonicalID: string, family?: string): GenerationKey | undefined {
  const lab = labOf(canonicalID);
  const lineage = lineageOf(family);
  const major = majorGenerationOf(canonicalID);

  if (!lab || !lineage || major === undefined) {
    return undefined;
  }
  return { lab, lineage, major };
}

export function canonicalIdentityOf(canonicalID: string, family?: string): CanonicalIdentity | undefined {
  const key = generationKeyOf(canonicalID, family);
  if (!key || family === undefined) {
    return undefined;
  }
  return { id: canonicalID, lab: key.lab, lineage: key.lineage, family, generation: key.major };
}

export function sameGeneration(left: CanonicalIdentity, right: CanonicalIdentity): boolean {
  return left.lab === right.lab && left.lineage === right.lineage && left.generation === right.generation;
}

function isSubset<T>(required: ReadonlySet<T>, available: ReadonlySet<T>): boolean {
  for (const item of required) {
    if (!available.has(item)) {
      return false;
    }
  }
  return true;
}

const MIN_SUBAGENT_CONTEXT = 200_000;
const MIN_SUBAGENT_OUTPUT = 32_768;
const SUBAGENT_INPUT_MODALITIES: ReadonlySet<Modality> = new Set(['text', 'image', 'pdf']);

function preservesSubagentInput(required: ReadonlySet<Modality>, available: ReadonlySet<Modality>): boolean {
  for (const item of required) {
    if (SUBAGENT_INPUT_MODALITIES.has(item) && !available.has(item)) {
      return false;
    }
  }
  return true;
}

export function preservesCapabilities(parent: EnabledModel, candidate: EnabledModel): boolean {
  const parentCapabilities = parent.capabilities;
  const candidateCapabilities = candidate.capabilities;
  const parentLimits = parent.limits;
  const candidateLimits = candidate.limits;

  if (!parentCapabilities || !candidateCapabilities || !parentLimits || !candidateLimits) {
    return false;
  }
  if (candidate.status === 'deprecated') {
    return false;
  }

  if (!candidateCapabilities.toolCall) {
    return false;
  }
  if (!candidateCapabilities.input.has('text') || !candidateCapabilities.output.has('text')) {
    return false;
  }

  if (!preservesSubagentInput(parentCapabilities.input, candidateCapabilities.input)) {
    return false;
  }
  if (!isSubset(parentCapabilities.output, candidateCapabilities.output)) {
    return false;
  }

  if (parentCapabilities.attachment && !candidateCapabilities.attachment) {
    return false;
  }
  if (parentCapabilities.structuredOutput && !candidateCapabilities.structuredOutput) {
    return false;
  }

  // A subagent starts with an empty context, so it needs working room rather than the parent's full window or max output.
  if (candidateLimits.context < Math.min(parentLimits.context, MIN_SUBAGENT_CONTEXT)) {
    return false;
  }
  if (candidateLimits.output < Math.min(parentLimits.output, MIN_SUBAGENT_OUTPUT)) {
    return false;
  }

  return true;
}

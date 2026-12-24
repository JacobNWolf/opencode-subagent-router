import type { Catalog, Model as ModelsDevModel } from '@opencode-ai/models';
import { regex } from 'arkregex';
import { compact as compactArray, groupBy, isEqual, mapValues, minBy, sortBy, uniqBy, uniqWith } from 'es-toolkit';

import { compact } from '../compact';
import { canonicalIdentityOf, labOf, preservesCapabilities, resolveCanonicalID, sameGeneration } from './identity';
import {
  cheapestChain,
  marketCost,
  priceScheduleOf,
  scheduleIsCheaperOrEqual,
  scheduleIsStrictlyCheaper,
} from './pricing';
import type {
  CanonicalIdentity,
  CostEstimate,
  EnabledModel,
  LadderRung,
  ModelLimits,
  ModelProfile,
  ModelRef,
  PriceSchedule,
  ResolveContext,
  Route,
  RouteTarget,
  RungTier,
} from './types';

export type { EnabledModel, LadderRung, ModelRef, ResolveContext, Route, RungTier } from './types';

const EFFORT = ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'] as const;
const EFFORT_RANK = new Map<string, number>(EFFORT.map((level, index) => [level, index]));
const DEFAULT_EFFORT_RANK = EFFORT.indexOf('medium');
const EFFORT_PREFERENCE_BY_TIER: Record<RungTier, ReadonlyArray<string>> = {
  lookup: ['none', 'minimal', 'low'],
  bounded: ['low'],
  focused: ['low'],
};
const SERVICE_TIER_SUFFIX = regex('-(?:fast|flex|ultrafast)$');
const LOOKUP_COST_RATIO_MAX = 0.15;

const marketCostsByCatalog = new WeakMap<Catalog, Map<string, CostEstimate>>();

type SourceWithCanonical = ModelsDevModel & { readonly canonical_model_id?: string | undefined };

export function formatModelRef(ref: ModelRef): string {
  return `${ref.providerID}/${ref.modelID}${ref.variant ? `#${ref.variant}` : ''}`;
}

function parseModel(id: string): ModelRef | undefined {
  const separator = id.indexOf('/');
  if (separator <= 0 || separator === id.length - 1) {
    return undefined;
  }

  return { providerID: id.slice(0, separator), modelID: id.slice(separator + 1) };
}

function variantMatches(routeVariant: string | ReadonlyArray<string> | undefined, parentVariant?: string): boolean {
  if (routeVariant === undefined) {
    return true;
  }

  const actual = parentVariant ?? 'default';
  if (typeof routeVariant === 'string') {
    return routeVariant === actual;
  }
  return routeVariant.includes(actual);
}

function routeRung(target: RouteTarget): ModelRef | undefined {
  const fast = parseModel(target.model);
  if (!fast || target.variant === undefined) {
    return fast;
  }
  return { ...fast, variant: target.variant };
}

/** Last matching route with at least one parseable target wins. Omit `parent.variant` to match every variant. */
export function matchRoute(parent: ModelRef, routes: ReadonlyArray<Route>): ReadonlyArray<ModelRef> {
  const parentId = `${parent.providerID}/${parent.modelID}`;
  for (const route of routes.toReversed()) {
    if (route.parent.model !== parentId || !variantMatches(route.parent.variant, parent.variant)) {
      continue;
    }

    const targets = 'model' in route.fast ? [route.fast] : route.fast;
    const rungs = compactArray(targets.map(routeRung));
    if (rungs.length > 0) {
      return rungs;
    }
  }
  return [];
}

function effortRank(value?: string): number {
  return EFFORT_RANK.get(value ?? 'medium') ?? DEFAULT_EFFORT_RANK;
}

function sameSelectableModel(enabled: EnabledModel, ref: ModelRef): boolean {
  return enabled.providerID === ref.providerID && enabled.modelID === ref.modelID;
}

function isValidOverride(parent: ModelRef, override: ModelRef): boolean {
  const sameModel = override.providerID === parent.providerID && override.modelID === parent.modelID;
  return !sameModel || effortRank(override.variant) < effortRank(parent.variant);
}

function overrideVariantSupported(override: ModelRef, enabledModels: ReadonlyArray<EnabledModel>): boolean {
  if (override.variant === undefined) {
    return true;
  }
  const known = enabledModels.find((model) => sameSelectableModel(model, override));
  return known === undefined || known.variants.has(override.variant);
}

function withinParentPriceCeiling(parent: ModelRef, override: ModelRef, models: ReadonlyArray<EnabledModel>): boolean {
  const parentModel = models.find((model) => sameSelectableModel(model, parent));
  const overrideModel = models.find((model) => sameSelectableModel(model, override));
  if (!parentModel?.cost || !overrideModel?.cost) {
    return true;
  }
  return scheduleIsCheaperOrEqual(
    overrideModel.cost,
    parentModel.cost,
    parentModel.limits?.context ?? Number.POSITIVE_INFINITY,
  );
}

function targetRef(enabled: EnabledModel, tier: RungTier): ModelRef {
  const variant = EFFORT_PREFERENCE_BY_TIER[tier].find((level) => enabled.variants.has(level));
  return compact({ providerID: enabled.providerID, modelID: enabled.modelID, variant });
}

function uniqueSourceModel(enabled: EnabledModel, catalog: Catalog): ModelsDevModel | undefined {
  const provider = catalog.providers[enabled.providerID];
  if (!provider) {
    return undefined;
  }

  const hits = uniqBy(
    compactArray([provider.models[enabled.modelID], enabled.sourceID ? provider.models[enabled.sourceID] : undefined]),
    (model) => model.id,
  );

  if (hits.length !== 1) {
    return undefined;
  }
  return hits[0];
}

/** Harness and subscription providers have no Models.dev offering of their own; read the upstream lab's listing instead. */
function upstreamSourceModel(canonicalID: string | undefined, catalog: Catalog): ModelsDevModel | undefined {
  const lab = canonicalID ? labOf(canonicalID) : undefined;
  if (!lab || !canonicalID) {
    return undefined;
  }
  return catalog.providers[lab]?.models[canonicalID.slice(lab.length + 1)];
}

function listedCostAgrees(openCode: PriceSchedule, listed: PriceSchedule): boolean {
  const openBase = openCode.bands[0]?.price;
  const listedBase = listed.bands[0]?.price;
  return (
    openBase !== undefined &&
    listedBase !== undefined &&
    openBase.input === listedBase.input &&
    openBase.output === listedBase.output
  );
}

function isZeroPriced(schedule: PriceSchedule): boolean {
  return schedule.bands.every((band) => band.price.input === 0 && band.price.output === 0);
}

function isNonZeroPriced(schedule: PriceSchedule | undefined): schedule is PriceSchedule {
  return schedule !== undefined && !isZeroPriced(schedule);
}

/**
 * Resolves a model's provider-level schedule before subscription fallback: preserves explicit OpenCode prices
 * (adopting richer matching provider tiers when untiered) and falls back to the provider's own Models.dev listing.
 */
function meteredCost(
  openCode: PriceSchedule | undefined,
  providerListed: PriceSchedule | undefined,
): PriceSchedule | undefined {
  if (openCode !== undefined) {
    if (
      openCode.bands.length === 1 &&
      providerListed &&
      providerListed.bands.length > 1 &&
      listedCostAgrees(openCode, providerListed)
    ) {
      return providerListed;
    }
    return openCode;
  }
  return providerListed;
}

/**
 * On metered/mixed providers, use only the provider's metered schedule (OpenCode price or provider listing).
 * On subscription providers (every model's metered schedule is missing or 0/0), use non-zero list prices instead.
 */
function actualCost(
  enabled: EnabledModel,
  metered: PriceSchedule | undefined,
  providerListed: PriceSchedule | undefined,
  upstreamListed: PriceSchedule | undefined,
  subscriptionProvider: boolean,
): PriceSchedule | undefined {
  if (!subscriptionProvider) {
    return metered;
  }

  const candidates = compactArray([providerListed, upstreamListed]);
  return candidates.find(isNonZeroPriced) ?? candidates[0] ?? enabled.cost;
}

function withActualCost(enabled: EnabledModel, cost: PriceSchedule | undefined): EnabledModel {
  if (cost === undefined || cost === enabled.cost) {
    return enabled;
  }
  return { ...enabled, cost };
}

function offeringAsEnabled(providerID: string, modelID: string, source: SourceWithCanonical): EnabledModel {
  return compact({
    providerID,
    modelID,
    sourceID: source.id,
    canonical: source.canonical_model_id,
    name: source.name,
    family: source.family,
    releaseDate: source.release_date,
    limits: source.limit,
    variants: new Set<string>(),
  }) satisfies EnabledModel;
}

function indexMarketCosts(catalog: Catalog): Map<string, CostEstimate> {
  const grouped = new Map<string, Map<string, Array<PriceSchedule>>>();

  for (const provider of Object.values(catalog.providers)) {
    for (const [modelID, source] of Object.entries(provider.models)) {
      const canonicalID = resolveCanonicalID(offeringAsEnabled(provider.id, modelID, source), catalog);
      const schedule = priceScheduleOf(source.cost);
      if (!canonicalID || !schedule) {
        continue;
      }

      const providers = grouped.get(canonicalID) ?? new Map<string, Array<PriceSchedule>>();
      const aliases = providers.get(provider.id) ?? [];
      aliases.push(schedule);
      providers.set(provider.id, aliases);
      grouped.set(canonicalID, providers);
    }
  }

  const estimates = new Map<string, CostEstimate>();
  for (const [canonicalID, providers] of grouped) {
    const estimate = marketCost(providers);
    if (estimate) {
      estimates.set(canonicalID, estimate);
    }
  }
  return estimates;
}

function familyOf(
  enabled: EnabledModel,
  source: ModelsDevModel | undefined,
  canonicalID: string | undefined,
  catalog: Catalog,
): string | undefined {
  if (enabled.family !== undefined) {
    return enabled.family;
  }
  if (source?.family !== undefined) {
    return source.family;
  }
  if (!canonicalID) {
    return undefined;
  }
  return catalog.models[canonicalID]?.family;
}

function buildProfiles(enabledModels: ReadonlyArray<EnabledModel>, catalog: Catalog): Array<ModelProfile> {
  let market = marketCostsByCatalog.get(catalog);

  if (!market) {
    market = indexMarketCosts(catalog);
    marketCostsByCatalog.set(catalog, market);
  }

  const resolved = enabledModels.map((enabled) => {
    const canonicalID = resolveCanonicalID(enabled, catalog);
    const providerSource = uniqueSourceModel(enabled, catalog);
    const upstreamSource = upstreamSourceModel(canonicalID, catalog);
    const providerListed = providerSource ? priceScheduleOf(providerSource.cost) : undefined;
    return {
      enabled,
      canonicalID,
      providerSource,
      upstreamSource,
      providerListed,
      metered: meteredCost(enabled.cost, providerListed),
      upstreamListed: upstreamSource ? priceScheduleOf(upstreamSource.cost) : undefined,
    };
  });

  const subscriptionProviders = mapValues(
    groupBy(resolved, (entry) => entry.enabled.providerID),
    (entries) => !entries.some(({ metered }) => isNonZeroPriced(metered)),
  );

  return resolved.map(
    ({ enabled, canonicalID, providerSource, upstreamSource, providerListed, metered, upstreamListed }) => {
      const source = providerSource ?? upstreamSource;
      const family = familyOf(enabled, source, canonicalID, catalog);
      const canonical = canonicalID ? canonicalIdentityOf(canonicalID, family) : undefined;
      const cost = actualCost(
        enabled,
        metered,
        providerListed,
        upstreamListed,
        subscriptionProviders[enabled.providerID] === true,
      );
      const marketEstimate = canonical ? market.get(canonical.id) : undefined;

      return compact({
        enabled: withActualCost(enabled, cost),
        source,
        canonical,
        marketCost: marketEstimate,
      });
    },
  );
}

export type ResolutionDetails = {
  readonly crossModel?:
    | 'models_dev_unavailable'
    | 'parent_not_in_catalog'
    | 'parent_decision_model'
    | 'parent_unresolved'
    | 'no_eligible_candidate'
    | 'no_unique_cheapest'
    | 'incomparable_candidates';
  readonly missing?: ReadonlyArray<'canonical' | 'cost' | 'limits' | 'market_cost'>;
  readonly superseded?: number;
  readonly dropped?: number;
};

type ResolvedProfile = ModelProfile & {
  readonly canonical: CanonicalIdentity;
  readonly marketCost: CostEstimate;
  readonly enabled: EnabledModel & {
    readonly cost: PriceSchedule;
    readonly limits: ModelLimits;
  };
};

type CrossModelResolution = {
  readonly candidates: ReadonlyArray<EnabledModel>;
  readonly costModels?: ReadonlyArray<EnabledModel>;
  readonly legacyModels?: ReadonlyArray<EnabledModel>;
  readonly details?: ResolutionDetails;
};

function isResolvedProfile(profile: ModelProfile): profile is ResolvedProfile {
  return (
    profile.canonical !== undefined &&
    profile.marketCost !== undefined &&
    profile.enabled.cost !== undefined &&
    profile.enabled.limits !== undefined
  );
}

function parentUnresolved(parent: ModelProfile | undefined): ResolutionDetails | undefined {
  if (!parent) {
    return { crossModel: 'parent_not_in_catalog' };
  }

  if (parent.source?.type === 'decision') {
    return { crossModel: 'parent_decision_model' };
  }

  const missing = compactArray([
    parent.canonical ? undefined : ('canonical' as const),
    parent.enabled.cost ? undefined : ('cost' as const),
    parent.enabled.limits ? undefined : ('limits' as const),
    parent.marketCost ? undefined : ('market_cost' as const),
  ]);
  if (missing.length === 0) {
    return undefined;
  }

  return { crossModel: 'parent_unresolved', missing };
}

function candidateSkip(parent: ResolvedProfile, candidate: ModelProfile, parentRef: ModelRef): string | undefined {
  if (sameSelectableModel(candidate.enabled, parentRef)) {
    return undefined;
  }
  if (candidate.enabled.providerID !== parent.enabled.providerID) {
    return 'different_provider';
  }

  if (!candidate.canonical) {
    return 'missing_canonical';
  }
  if (!candidate.enabled.cost) {
    return 'missing_cost';
  }
  if (!candidate.marketCost) {
    return 'missing_market_cost';
  }
  if (candidate.source?.type === 'decision') {
    return 'decision_model';
  }

  if (!sameGeneration(candidate.canonical, parent.canonical)) {
    return 'different_generation';
  }
  if (!preservesCapabilities(parent.enabled, candidate.enabled)) {
    return 'capabilities';
  }

  if (!scheduleIsStrictlyCheaper(candidate.enabled.cost, parent.enabled.cost, parent.enabled.limits.context)) {
    return 'actual_cost';
  }
  if (
    !scheduleIsStrictlyCheaper(candidate.marketCost.schedule, parent.marketCost.schedule, parent.enabled.limits.context)
  ) {
    return 'market_cost';
  }

  return undefined;
}

function isServiceTierAlias(profile: ModelProfile, profiles: ReadonlyArray<ModelProfile>): boolean {
  const hasSuffix = SERVICE_TIER_SUFFIX.test(profile.enabled.modelID);
  const { speedBase } = profile.enabled;
  if (!hasSuffix && speedBase === undefined) {
    return false;
  }

  return profiles.some((other) => {
    if (
      other === profile ||
      other.enabled.providerID !== profile.enabled.providerID ||
      SERVICE_TIER_SUFFIX.test(other.enabled.modelID) ||
      other.enabled.speedBase !== undefined
    ) {
      return false;
    }
    const matchesCanonical =
      hasSuffix && profile.canonical !== undefined && other.canonical?.id === profile.canonical.id;
    const matchesSpeedBase = speedBase !== undefined && other.enabled.modelID === speedBase;
    return matchesCanonical || matchesSpeedBase;
  });
}

function releaseOf(profile: ModelProfile): string {
  return profile.source?.release_date ?? profile.enabled.releaseDate ?? '';
}

function isSuperseded(candidate: ResolvedProfile, pool: ReadonlyArray<ResolvedProfile>, maxContext: number): boolean {
  return pool.some(
    (other) =>
      other !== candidate &&
      other.canonical.family === candidate.canonical.family &&
      releaseOf(other) > releaseOf(candidate) &&
      !scheduleIsStrictlyCheaper(candidate.marketCost.schedule, other.marketCost.schedule, maxContext),
  );
}

function isBaseID(profile: ResolvedProfile): boolean {
  return profile.canonical.id.endsWith(`/${profile.enabled.modelID}`);
}

function collapseAliases(candidates: ReadonlyArray<ResolvedProfile>): Array<ResolvedProfile> {
  const preferred = sortBy(candidates, [(profile) => !isBaseID(profile), (profile) => profile.enabled.modelID.length]);

  // Equal-price aliases fail the ladder's strict price ordering.
  return uniqWith(
    preferred,
    (left, right) => left.canonical.id === right.canonical.id && isEqual(left.enabled.cost, right.enabled.cost),
  );
}

function resolveCrossModel(
  parentRef: ModelRef,
  enabledModels: ReadonlyArray<EnabledModel>,
  catalog: Catalog,
): CrossModelResolution {
  const profiles = buildProfiles(enabledModels, catalog);
  const costModels = profiles.map((profile) => profile.enabled);
  const parent = profiles.find((profile) => sameSelectableModel(profile.enabled, parentRef));
  const unresolved = parentUnresolved(parent);
  if (unresolved || !parent || !isResolvedProfile(parent)) {
    return { candidates: [], costModels, details: unresolved ?? { crossModel: 'parent_not_in_catalog' } };
  }

  const eligible = profiles.filter(
    (candidate): candidate is ResolvedProfile =>
      candidateSkip(parent, candidate, parentRef) === undefined &&
      !sameSelectableModel(candidate.enabled, parentRef) &&
      isResolvedProfile(candidate),
  );

  const baseEligible = eligible.filter((candidate) => !isServiceTierAlias(candidate, profiles));
  const currentPool = [parent, ...baseEligible];
  const current = baseEligible.filter(
    (candidate) => !isSuperseded(candidate, currentPool, parent.enabled.limits.context),
  );
  const candidates = collapseAliases(current);

  const chain = cheapestChain(candidates, parent.enabled.limits.context);
  if (chain.length === 0) {
    const excluded = profiles.filter(
      (profile) =>
        candidateSkip(parent, profile, parentRef) === 'capabilities' ||
        isServiceTierAlias(profile, profiles) ||
        (isResolvedProfile(profile) && baseEligible.includes(profile) && !current.includes(profile)),
    );
    const legacyModels = enabledModels.filter(
      (model) => !excluded.some((profile) => sameSelectableModel(model, profile.enabled)),
    );

    return {
      candidates: [],
      costModels,
      legacyModels,
      details: { crossModel: candidates.length === 0 ? 'no_eligible_candidate' : 'no_unique_cheapest' },
    };
  }

  const superseded = baseEligible.length - current.length;
  const dropped = candidates.length - chain.length;
  const selected = chain.map((candidate) => candidate.enabled);
  if (superseded === 0 && dropped === 0) {
    return { candidates: selected, costModels };
  }

  const details: ResolutionDetails =
    superseded > 0 && dropped > 0
      ? { superseded, crossModel: 'incomparable_candidates', dropped }
      : superseded > 0
        ? { superseded }
        : { crossModel: 'incomparable_candidates', dropped };

  return { candidates: selected, costModels, details };
}

function resolveLowEffort(parent: ModelRef, enabledModels: ReadonlyArray<EnabledModel>): ModelRef | undefined {
  const self = enabledModels.find((model) => sameSelectableModel(model, parent));
  if (effortRank(parent.variant) < effortRank('high') || !self?.variants.has('low')) {
    return undefined;
  }

  return { ...parent, variant: 'low' };
}

function legacyInputCost(model: EnabledModel): number {
  return model.cost?.bands[0]?.price.input ?? Number.POSITIVE_INFINITY;
}

function isLegacyServiceTierSibling(self: EnabledModel, candidate: EnabledModel): boolean {
  if (SERVICE_TIER_SUFFIX.test(self.modelID) || self.speedBase !== undefined) {
    return false;
  }

  return (
    candidate.speedBase === self.modelID ||
    (candidate.modelID.startsWith(`${self.modelID}-`) && SERVICE_TIER_SUFFIX.test(candidate.modelID))
  );
}

function resolveLegacySibling(
  parent: ModelRef,
  enabledModels: ReadonlyArray<EnabledModel>,
  costModels: ReadonlyArray<EnabledModel> = enabledModels,
): ModelRef | undefined {
  const self = enabledModels.find((model) => sameSelectableModel(model, parent));
  if (!self?.family) {
    return undefined;
  }

  const cheap = minBy(
    enabledModels.filter(
      (model) =>
        model.providerID === parent.providerID &&
        model.family === self.family &&
        model.capabilities?.toolCall === true &&
        model.status !== 'deprecated' &&
        !isLegacyServiceTierSibling(self, model) &&
        legacyInputCost(model) < legacyInputCost(self) &&
        withinParentPriceCeiling(parent, model, costModels),
    ),
    legacyInputCost,
  );
  if (!cheap) {
    return undefined;
  }
  return targetRef(cheap, 'lookup');
}

function baseOutputCost(model: EnabledModel): number | undefined {
  const output = model.cost?.bands[0]?.price.output;
  return output !== undefined && Number.isFinite(output) && output >= 0 ? output : undefined;
}

function buildCostRatios(parent: ModelRef, models: ReadonlyArray<EnabledModel>): Map<string, number> {
  const ratios = new Map<string, number>();
  const parentModel = models.find((model) => sameSelectableModel(model, parent));
  const parentOutput = parentModel ? baseOutputCost(parentModel) : undefined;
  if (parentOutput === undefined || parentOutput <= 0) {
    return ratios;
  }

  for (const model of models) {
    const output = baseOutputCost(model);
    if (output !== undefined) {
      ratios.set(`${model.providerID}/${model.modelID}`, output / parentOutput);
    }
  }
  return ratios;
}

function rungTierOf(
  isSameModel: boolean,
  ratio: number | undefined,
  index: number,
  total: number,
  crossModelCount: number,
): RungTier {
  if (isSameModel) {
    return 'focused';
  }
  if (index === 0 && (ratio === undefined || ratio <= LOOKUP_COST_RATIO_MAX || total === 1 || crossModelCount >= 2)) {
    return 'lookup';
  }
  return 'bounded';
}

function collapseCrossModelCandidates(candidates: ReadonlyArray<EnabledModel>): ReadonlyArray<EnabledModel> {
  const first = candidates[0];
  const last = candidates.at(-1);
  if (candidates.length <= 2 || !first || !last) {
    return candidates;
  }
  return [first, last];
}

export function labelLadder(
  parent: ModelRef,
  rungs: ReadonlyArray<ModelRef>,
  costRatios: ReadonlyMap<string, number>,
): ReadonlyArray<LadderRung> {
  const crossModelCount = rungs.filter(
    (ref) => !(ref.providerID === parent.providerID && ref.modelID === parent.modelID),
  ).length;
  return rungs.map((ref, index) => {
    const isSameModel = ref.providerID === parent.providerID && ref.modelID === parent.modelID;
    const ratio = isSameModel ? 1 : costRatios.get(`${ref.providerID}/${ref.modelID}`);
    const tier = rungTierOf(isSameModel, ratio, index, rungs.length, crossModelCount);
    return compact({ ref, tier, costRatio: ratio, label: formatModelRef(ref) });
  });
}

export type FastResolution = {
  /** Cheapest first; empty when no fast target exists. */
  readonly rungs: ReadonlyArray<ModelRef>;
  readonly ladder: ReadonlyArray<LadderRung>;
  readonly reason:
    | 'explicit_route'
    | 'same_generation_cheaper'
    | 'same_model_low'
    | 'exact_family_sibling'
    | 'no_fast_target';
  readonly details?: ResolutionDetails;
};

export function resolveFastDecision(
  parent: ModelRef,
  enabledModels: ReadonlyArray<EnabledModel>,
  context: ResolveContext = {},
): FastResolution {
  const matchedRoutes = matchRoute(parent, context.routes ?? []);
  if (matchedRoutes.length > 0) {
    const costModels = context.modelsDev
      ? buildProfiles(enabledModels, context.modelsDev).map((p) => p.enabled)
      : enabledModels;
    const override = matchedRoutes.filter(
      (rung) =>
        isValidOverride(parent, rung) &&
        overrideVariantSupported(rung, enabledModels) &&
        withinParentPriceCeiling(parent, rung, costModels),
    );
    if (override.length > 0) {
      const costRatios = buildCostRatios(parent, costModels);
      return { rungs: override, ladder: labelLadder(parent, override, costRatios), reason: 'explicit_route' };
    }
  }

  const crossModel: CrossModelResolution = context.modelsDev
    ? resolveCrossModel(parent, enabledModels, context.modelsDev)
    : { candidates: [], legacyModels: enabledModels, details: { crossModel: 'models_dev_unavailable' } };
  const costModels = crossModel.costModels ?? enabledModels;
  const costRatios = buildCostRatios(parent, costModels);
  const details = crossModel.details === undefined ? {} : { details: crossModel.details };

  if (crossModel.candidates.length > 0) {
    const selected = collapseCrossModelCandidates(crossModel.candidates);
    const lowEffort = resolveLowEffort(parent, enabledModels);
    const total = selected.length + (lowEffort ? 1 : 0);
    const candidateEntries = selected.map((candidate, index): LadderRung => {
      const costRatio = costRatios.get(`${candidate.providerID}/${candidate.modelID}`);
      const tier = rungTierOf(false, costRatio, index, total, selected.length);
      const ref = targetRef(candidate, tier);
      return compact({ ref, tier, costRatio, label: formatModelRef(ref) });
    });
    const ladder: ReadonlyArray<LadderRung> = lowEffort
      ? [
          ...candidateEntries,
          compact({
            ref: lowEffort,
            tier: 'focused' as const,
            costRatio: costRatios.get(`${lowEffort.providerID}/${lowEffort.modelID}`),
            label: formatModelRef(lowEffort),
          }),
        ]
      : candidateEntries;
    return {
      rungs: ladder.map((rung) => rung.ref),
      ladder,
      reason: 'same_generation_cheaper',
      ...details,
    };
  }

  const lowEffort = resolveLowEffort(parent, enabledModels);
  if (lowEffort) {
    const rungs = [lowEffort];
    return { rungs, ladder: labelLadder(parent, rungs, costRatios), reason: 'same_model_low', ...details };
  }

  const sibling = resolveLegacySibling(parent, crossModel.legacyModels ?? enabledModels, costModels);
  if (sibling) {
    const rungs = [sibling];
    return { rungs, ladder: labelLadder(parent, rungs, costRatios), reason: 'exact_family_sibling', ...details };
  }

  return { rungs: [], ladder: [], reason: 'no_fast_target', ...details };
}

export function resolveFast(
  parent: ModelRef,
  enabledModels: ReadonlyArray<EnabledModel>,
  context: ResolveContext = {},
): ModelRef | undefined {
  return resolveFastDecision(parent, enabledModels, context).rungs[0];
}

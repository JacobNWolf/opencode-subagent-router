import { regex } from 'arkregex';

import { formatModelRef } from './routing/resolve-fast';
import type { EnabledModel, LadderRung, ModelRef } from './routing/types';

export const INSTRUCTION_KEY = 'subagent-router';
const WHITESPACE = regex.as<string>(String.raw`\s`);

const TIER_GUIDANCE: Record<LadderRung['tier'], string> = {
  lookup: 'file search, grep, listing, short read-only lookup, summarizing/quoting code, simple mechanical renames',
  bounded:
    'read-only research across files or repositories, scoped edits, writing tests, code review, bounded single-module implementation',
  focused:
    'multi-file implementation or detailed tracing that needs editing context (same model, lower reasoning effort)',
};

export function buildRoutingInstruction(parent: ModelRef, ladder: ReadonlyArray<LadderRung>): string {
  const parentSpec = formatModelRef(parent);
  const lines = [
    'Subagent model routing: When invoking `subagent` (pass `model`) or `delegate_task` (pass `target.model` and `target.options: [{ id: "variant", value }]`), explicitly choose the cheapest tier that fits the task:',
    ...ladder.map((rung) => `- \`${rung.label}\` (${rung.tier}): ${TIER_GUIDANCE[rung.tier]}.`),
    `- \`${parentSpec}\` (parent): architecture, cross-system design, subtle debugging/race conditions, or when uncertain.`,
    'Prefer a cheaper rung over `focused` for read-only research.',
    'Never pick a model outside this list unless the user explicitly requested it. Always specify the model (including the parent model for hard work).',
  ];
  return lines.join('\n');
}

export function parseModelSpec(raw: string): ModelRef | undefined {
  const trimmed = raw.trim();
  if (!trimmed || WHITESPACE.exec(trimmed) !== null) {
    return undefined;
  }

  const slash = trimmed.indexOf('/');
  if (slash <= 0 || slash === trimmed.length - 1) {
    return undefined;
  }

  const providerID = trimmed.slice(0, slash);
  const rest = trimmed.slice(slash + 1);
  const hash = rest.indexOf('#');
  if (hash === -1) {
    return { providerID, modelID: rest };
  }

  const modelID = rest.slice(0, hash);
  const variant = rest.slice(hash + 1);
  if (!modelID || !variant || variant.includes('#')) {
    return undefined;
  }

  return { providerID, modelID, variant };
}

export function sameModelRef(a: ModelRef, b: ModelRef): boolean {
  return a.providerID === b.providerID && a.modelID === b.modelID && a.variant === b.variant;
}

export const ParentChoiceKind = {
  omitted: 'omitted',
  keptParent: 'kept_parent',
  downgraded: 'downgraded',
  pinned: 'pinned',
  invalid: 'invalid',
} as const;

export type ParentChoiceKind = (typeof ParentChoiceKind)[keyof typeof ParentChoiceKind];

export type ParentChoice =
  | { readonly kind: typeof ParentChoiceKind.omitted }
  | { readonly kind: typeof ParentChoiceKind.keptParent; readonly ref: ModelRef }
  | { readonly kind: typeof ParentChoiceKind.downgraded; readonly rung: LadderRung }
  | { readonly kind: typeof ParentChoiceKind.pinned; readonly ref: ModelRef }
  | { readonly kind: typeof ParentChoiceKind.invalid; readonly raw: string };

export function classifyParentModel(
  rawModel: string | undefined,
  parent: ModelRef,
  ladder: ReadonlyArray<LadderRung>,
  catalog: ReadonlyArray<EnabledModel> | undefined,
  advertisedLadder?: ReadonlyArray<LadderRung>,
): ParentChoice {
  if (rawModel === undefined) {
    return { kind: ParentChoiceKind.omitted };
  }

  const parsed = parseModelSpec(rawModel);
  if (!parsed) {
    return { kind: ParentChoiceKind.invalid, raw: rawModel };
  }

  if (sameModelRef(parsed, parent)) {
    return { kind: ParentChoiceKind.keptParent, ref: parsed };
  }

  const matched = ladder.find((rung) => sameModelRef(rung.ref, parsed));
  if (matched) {
    return { kind: ParentChoiceKind.downgraded, rung: matched };
  }

  const exists =
    catalog === undefined ||
    catalog.some((model) => model.providerID === parsed.providerID && model.modelID === parsed.modelID);
  if (!exists) {
    return { kind: ParentChoiceKind.invalid, raw: rawModel };
  }

  const advertised = advertisedLadder?.find((rung) => sameModelRef(rung.ref, parsed));
  if (advertised) {
    return { kind: ParentChoiceKind.downgraded, rung: advertised };
  }

  return { kind: ParentChoiceKind.pinned, ref: parsed };
}

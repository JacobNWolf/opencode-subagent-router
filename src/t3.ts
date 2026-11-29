import { regex } from 'arkregex';
import { Match, Option, Schema } from 'effect';
import { isNotNil, isPlainObject, omit } from 'es-toolkit';

import type { ModelRef } from './routing/resolve-fast';

const DELEGATE_TOOL = regex.as<string, { flags: 'i' }>(
  String.raw`^(?:mcp__)?t3[-_]code(?:[-_][\da-f]{8}(?:[-_][\da-f]{4}){3}[-_][\da-f]{12})?(?:__|_)delegate_task$`,
  'i',
);

const OptionValue = Schema.Union([Schema.String, Schema.Boolean, Schema.Finite]);
type Selection = { id: string; value: typeof OptionValue.Type };

const decodeInput = Schema.decodeUnknownOption(
  Schema.Struct({
    task: Schema.String,
    role: Schema.optionalKey(Schema.String),
    target: Schema.optionalKey(
      Schema.Struct({
        model: Schema.optionalKey(Schema.String),
        providerInstanceId: Schema.optionalKey(Schema.String),
        driverKind: Schema.optionalKey(Schema.String),
        environmentId: Schema.optionalKey(Schema.String),
        projectId: Schema.optionalKey(Schema.String),
        options: Schema.optionalKey(
          Schema.Union([
            Schema.Record(Schema.String, OptionValue),
            Schema.mutable(Schema.Array(Schema.Struct({ id: Schema.String, value: OptionValue }))),
          ]),
        ),
      }),
    ),
  }),
);

type Skip = {
  readonly level: 'info' | 'warn';
  readonly skip: 'invalid_delegation_input' | 'unsupported_target' | 'pinned_model' | 'inherited_variant';
};

type T3Delegation =
  | Skip
  | {
      readonly task: { readonly agent: string | undefined; readonly prompt: string };
      /** Combined `model` (and string `variant` option, if present) supplied by the caller. */
      readonly model: string | undefined;
      /** Removes an invalid caller-supplied model (and its variant option) so delegation falls back to parent. */
      readonly stripModel: () => void;
      /** Rewrites the tool input in place, or returns why it could not. */
      readonly apply: (fast: ModelRef, parent: ModelRef) => Skip | undefined;
    };

export const isT3DelegateTool = (tool: string) => DELEGATE_TOOL.test(tool);

function optionsWithVariant(selections: Array<Selection>, variant?: string): Array<Selection> {
  const withoutVariant = selections.filter(({ id }) => id !== 'variant');
  if (variant === undefined) {
    return withoutVariant;
  }
  return [...withoutVariant, { id: 'variant', value: variant }];
}

type MutableTarget = {
  model?: string;
  options?: Array<Selection> | Record<string, typeof OptionValue.Type>;
};

function isMutableDelegationInput(value: unknown): value is { target?: MutableTarget } {
  return isPlainObject(value);
}

export function readT3Delegation(input: unknown): T3Delegation {
  const delegation = Option.getOrUndefined(decodeInput(input));
  if (!delegation || !isMutableDelegationInput(input)) {
    return { level: 'warn', skip: 'invalid_delegation_input' };
  }

  const {
    model,
    options,
    driverKind = 'opencode',
    providerInstanceId,
    environmentId,
    projectId,
  } = delegation.target ?? {};

  if (driverKind !== 'opencode' || [providerInstanceId, environmentId, projectId].some(isNotNil)) {
    return { level: 'info', skip: 'unsupported_target' };
  }

  const selections = Array.isArray(options)
    ? options
    : Object.entries(options ?? {}).map(([id, value]) => ({ id, value }));

  const clearsOptions = options !== undefined && selections.length === 0;
  const variantSelection = selections.find(({ id }) => id === 'variant');
  if (model === undefined && (clearsOptions || variantSelection !== undefined)) {
    return { level: 'info', skip: 'pinned_model' };
  }

  const rawModel = Match.value({ model, variant: variantSelection?.value }).pipe(
    Match.when(
      { model: (value): value is string => typeof value === 'string' && !value.includes('#'), variant: Match.string },
      ({ model: base, variant }) => `${base}#${variant}`,
    ),
    Match.orElse(({ model: base }) => base),
  );

  return {
    task: { agent: delegation.role, prompt: delegation.task },
    model: rawModel,
    stripModel: () => {
      const remaining = selections.filter(({ id }) => id !== 'variant');
      const dropOptions = variantSelection !== undefined && remaining.length === 0;
      const nextTarget: MutableTarget = omit(input.target ?? {}, dropOptions ? ['model', 'options'] : ['model']);

      if (variantSelection !== undefined && remaining.length > 0 && options !== undefined) {
        nextTarget.options = Array.isArray(options) ? remaining : omit(options, ['variant']);
      }

      if (Object.keys(nextTarget).length === 0) {
        delete input.target;
      } else {
        input.target = nextTarget;
      }
    },
    apply: (fast, parent) => {
      // T3's OpenCode V2 adapter only reads `variant`; cross-model switches do not lose other provider settings.
      const sameModel = fast.providerID === parent.providerID && fast.modelID === parent.modelID;

      // Same-model inheritance cannot clear just the variant without discarding other inherited options.
      if (sameModel && fast.variant === undefined) {
        return { level: 'info', skip: 'inherited_variant' };
      }

      const existingTarget = typeof input.target === 'object' && input.target !== null ? input.target : undefined;
      input.target = {
        ...existingTarget,
        model: `${fast.providerID}/${fast.modelID}`,
        options: optionsWithVariant(selections, fast.variant),
      };

      return undefined;
    },
  };
}

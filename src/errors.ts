import { Effect, Schema } from 'effect';

const OpenCodeErrorSchema = Schema.TaggedStruct('OpenCodeError', {
  operation: Schema.String,
  cause: Schema.Unknown,
});

export type OpenCodeError = typeof OpenCodeErrorSchema.Type;

export const openCodeError = (operation: string, cause: unknown): OpenCodeError =>
  OpenCodeErrorSchema.make({ operation, cause });

const OperationTimeoutErrorSchema = Schema.TaggedStruct('OperationTimeoutError', {
  operation: Schema.String,
  timeoutMs: Schema.Number,
});

export type OperationTimeoutError = typeof OperationTimeoutErrorSchema.Type;

const operationTimeoutError = (operation: string, timeoutMs: number): OperationTimeoutError =>
  OperationTimeoutErrorSchema.make({ operation, timeoutMs });

export function withOperationTimeout<A, E, R>(
  effect: Effect.Effect<A, E, R>,
  operation: string,
  timeoutMs: number,
): Effect.Effect<A, E | OperationTimeoutError, R> {
  return effect.pipe(
    Effect.timeoutOrElse({
      duration: timeoutMs,
      orElse: () => Effect.fail(operationTimeoutError(operation, timeoutMs)),
    }),
  );
}

---
'@jacobwolf/opencode-subagent-router': minor
---

Replaces Jev and OpenRouter with a native same-provider fallback evaluator via OpenCode V2's `experimental.generate.text` API:

- Adds `src/evaluate.ts` with ladder-aware prompt building, `Effect.Schema` JSON decoding, timeout handling, and verdict mapping.
- Adds `evaluator` option (`'lowest' | 'none' | ModelRef` or model spec string, defaulting to `'lowest'`) and updates default `timeoutMs` (`3000`) and `confidenceMin` (`0.6`).
- Removes `src/jev.ts`, `src/decide.ts`, OpenRouter API key resolution, and the installer's OpenRouter auth notice.

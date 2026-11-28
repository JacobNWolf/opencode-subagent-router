---
'@jacobwolf/opencode-subagent-router': minor
---

Adds an opt-in vector-assisted escalation guard powered by pure-TypeScript Model2Vec embeddings and SQLite BLOB storage:

- Adds SQLite migration `0002_create_prompt_vectors` and repository queries (`insertVector`, `findSettledVectors`) storing L2-normalized `Float32Array` embeddings as `BLOB`s indexed by canonical model identity (`canonicalModelKey`, matching across OpenRouter, OpenAI, Anthropic, and Claude Agent) with zero extra npm or native dependencies.
- Implements a hardened pure-TS Model2Vec engine (`src/telemetry/model2vec.ts`) using Effect's `FetchHttpClient` and `Stream` with a verified model manifest pinned to immutable 40-character Hugging Face commit SHAs (`minishlab/potion-base-2M` and `minishlab/potion-base-8M`), HTTPS-only host-allowlisted manual redirect handling, streaming byte-size caps, Bun `CryptoHasher` SHA-256 verification on both downloads and cache reads, path-traversal containment, restrictive `0o600`/`0o700` atomic cache writes, and bounds-checked Safetensors/WordPiece parsing.
- Adds an offline zero-download `ngram` fallback embedder (`Bun.hash.murmur32v3`), non-blocking single-flight `Deferred` initialization (`createEmbedderHandle`), and conservative step-up escalation (`shouldEscalate`, `stepUpTarget`) gated behind `options.vectors` (default `{ enabled: false, backend: 'model2vec', model: 'minishlab/potion-base-2M' }`).
- Integrates history-based escalation into `execute.before` for both parent-chosen and fallback-evaluator downgrades across native `subagent` and T3 `delegate_task`, logging `history_escalated` and recording `decisionSource: 'escalated'`.

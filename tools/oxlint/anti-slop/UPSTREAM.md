# anti-slop (Effect rules)

- Source repository: https://github.com/dmmulroy/anti-slop
- Source commit: `63dbb09f73438e550a6991dc6d778f979ffbf183`
- Source path: `skills/install-anti-slop/assets/anti-slop/effect/` and `LICENSE`
- Installed paths:
  - `tools/oxlint/anti-slop/LICENSE`
  - `tools/oxlint/anti-slop/effect/index.ts`
  - `tools/oxlint/anti-slop/effect/shared/tagged-values.ts`
  - `tools/oxlint/anti-slop/effect/rules/no-manual-effect-error-tag.ts`
  - `tools/oxlint/anti-slop/effect/rules/no-manual-tag-comparison.ts`
  - `tools/oxlint/anti-slop/effect/rules/no-manual-tagged-construction.ts`
  - `tools/oxlint/anti-slop/effect/rules/no-service-constructor-imports.ts`
  - `tools/oxlint/anti-slop/effect/rules/prefer-effect-match.ts`
- Deviations: Only the opt-in Effect plugin (`anti-slop-effect`) was vendored, as generic rules are covered by `@cloudflare/oxlint-config` (via `@nkzw/oxlint-config`).

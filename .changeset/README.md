# Changesets and releases

Changesets manages this package's version and `CHANGELOG.md`. Publishing stays in
[the tag-triggered workflow](../.github/workflows/publish.yml): pushing a `v*` tag runs
checks and `npm stage publish`. Changesets never publishes, creates tags, or commits
files in this setup. No additional tokens or GitHub Actions are needed.

Use the repository's Mise toolchain (`mise install`), including Node.js 24 and Bun.
Changesets 3 requires a newer Node.js version than the published package's Node.js 20
runtime minimum.

## Add a release note

For a user-facing fix or feature, run this on your working branch:

```bash
bun run changeset
```

Select `@jacobwolf/opencode-subagent-router`, choose a bump, and describe the change
from a user's perspective. Commit the generated `.changeset/<name>.md` alongside
the code. Several PRs can contribute notes to the same release.

- **patch**: backward-compatible fixes (`0.5.0` → `0.5.1`).
- **minor**: backward-compatible features (`0.5.0` → `0.6.0`).
- **major**: breaking changes (`0.5.0` → `1.0.0`). Changesets does not automatically
  downgrade major bumps to minor bumps for `0.x` packages. If intentionally keeping
  a breaking release in `0.x`, choose minor and clearly document the migration.

The CLI creates a Markdown file like this (the filename is arbitrary):

```markdown
---
'@jacobwolf/opencode-subagent-router': patch
---

Preserve the parent model when provider metadata is unavailable.
```

Documentation, tests, and tooling-only changes do not need a release note unless
they should ship as a new package version. This setup does not enforce a changeset
on every PR. It also does not backfill changelogs for already-published releases.

## Prepare a release

Start from up-to-date `main` with a clean working tree, then use your normal PR
process for the release preparation:

```bash
bun install --frozen-lockfile
bun run changeset:status
bun run version-packages
```

`changeset:status` previews the pending release without changing files.
`version-packages` consumes pending notes, updates `package.json`, creates or
updates `CHANGELOG.md`, and refreshes `bun.lock`. Multiple notes are combined into
one release using the highest requested bump, not one version bump per note.
Do not manually bump the version first.

Review the version, changelog, lockfile, and deleted changeset files. Run the checks
listed in the root README, commit the release-preparation changes, and merge them
before creating the release tag. No version or changelog is generated until there
is a pending changeset to consume.

## Stage and approve the release

1. In GitHub, draft a release with a tag matching the merged package version
   (for example, `v0.5.1`), targeting the **release-preparation commit on `main`**.
2. Copy that version's entry from `CHANGELOG.md` into the GitHub release description.
   GitHub's auto-generated release notes do not use Changesets; the two are not
   synchronized automatically in this setup.
3. Publish the GitHub release, creating its tag. The tag push triggers the existing
   Publish workflow, which verifies the tag matches `package.json`, runs checks,
   and stages the package with `npm stage publish`.
4. After the workflow succeeds, review and approve the staged publication on npm.
   A GitHub release or successful staging run alone does not make the npm version
   available to users.

If you push the tag from Git instead, that push triggers staging; creating a GitHub
release for an already-existing tag does not trigger a second staging run. A draft
GitHub release alone does not start publishing.

Do **not** run `changeset publish`, `changeset git-tag`, or `npm publish` as part of
this flow. Keep the existing npm trusted-publisher/staged-publishing configuration;
Changesets' publish command does not currently support staged publishing. The
`stagedPublishing` Changesets config option is not supported and is intentionally
omitted.

See the [Changesets documentation](https://changesets.dev) for more background.

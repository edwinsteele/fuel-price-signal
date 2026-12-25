# Technical memory index

Atomic, load-bearing gotchas about this repo — the kind that are cheap to read and
expensive to rediscover. One fact per file, with `name` / `description` / `type`
frontmatter and wiki-style `[[name]]` links between related facts.

**Where things live.** Rules for *how we work* (git, PRs, review, experiment
scripts) are in [CONVENTIONS.md](../CONVENTIONS.md). Architecture is in
[AGENTS.md](../../AGENTS.md). Current model state is in [STATUS.md](../STATUS.md).
This directory holds the residue that fits none of those: traps in specific code
paths, specific data, and specific tools.

**Reading it.** `grep -l <term> docs/memory/*.md`, or scan the hooks below and open
the one file you need. Each hook is written to be enough to tell you whether you
need the file, not enough to substitute for it.

**Adding one.** See [AGENTS.md § Technical memories](../../AGENTS.md#technical-memories)
for the write protocol — classify, check for a duplicate, one fact per file, add a hook
here. Straight to `main`, no PR.

Provenance: these were `bd remember` entries until 2026-09-08; see
[MIGRATION.md](MIGRATION.md) for the full accounting of all 53.

## Experiments and the locked feature set

- [five-all-nan-lga-trough-columns](five-all-nan-lga-trough-columns.md) — five locked columns are permanently 100% NaN, so a complete-case mask over the locked set selects **zero rows**, silently.
- [aggregate-py-unpaired-seed-median](aggregate-py-unpaired-seed-median.md) — published per-fold screen deltas are a difference of medians over *paired* seeds, and can have the wrong sign. Deliberately unfixed; compute the paired version yourself if you read signs.
- [run-outputs-live-where-the-run-ran](run-outputs-live-where-the-run-ran.md) — run inputs, outputs and logs are gitignored: a worktree has none, or an older session's copy under the same path. Read the primary's by absolute path, edit only in the worktree.

## The signal and the workbench

- [brim-bridge-threshold-unvalidated](brim-bridge-threshold-unvalidated.md) — `FALLING_CENTS_PER_DAY = -0.5` was reasoned, not measured, and lands on the **median** of the drift distribution, the least stable cut available. Don't re-tune it by eye.
- [inspect-workbench-shared-sqlite-connection-serializes-routes](inspect-workbench-shared-sqlite-connection-serializes-routes.md) — workbench pages share one serialized sqlite3 connection; every API route needs its own per-request connection.

## api-contract.md / iOS client wire format

- [api-contract-generated-at-not-an-identity](api-contract-generated-at-not-an-identity.md) — the iOS client rejects fractional seconds, so adding sub-second precision to `generated_at` fails every decode.
- [api-contract-byte-identical-copy-wording-trap](api-contract-byte-identical-copy-wording-trap.md) — the app vendors this doc byte-for-byte, so "this repo"/"here"/"this copy" is false in one of the two homes. Name repos.

## Tests, reviews and tooling

- [test-discrimination-claims-need-mutation](test-discrimination-claims-need-mutation.md) — "this test catches X" needs the mutation *run*, with `__pycache__` cleared around it or pytest may run stale bytecode.
- [codex-pr-review-integration](codex-pr-review-integration.md) — findings are INLINE comments (`pulls/N/comments`) and a clean pass can be a bare 👍; `gh pr view` shows neither. Auto-review is off: request with one `@codex review` per pushed head.
- [pr-labels-not-inherited-from-issue](pr-labels-not-inherited-from-issue.md) — a PR for a `design` issue opened without `--label design` silently skips `signal-regression.yml`'s `signal-diff` job.
- [venv-corruption-concurrent-uv](venv-corruption-concurrent-uv.md) — `ModuleNotFoundError` for a locked package means two concurrent `uv run`s half-synced `.venv`. Only fix: `rm -rf .venv && uv sync`. Run pipeline stages sequentially.

# Automation workflow

> **Status: the Cloud Routine is enabled and confirmed working.** Phase 7 of [#398](https://github.com/edwinsteele/fuel-price-signal/issues/398) is done. The `fps-sk0` blocker (`bd dolt push` couldn't authenticate, [#384](https://github.com/edwinsteele/fuel-price-signal/issues/384), closed as moot) is gone with `bd` deleted; a first live fire after re-enabling (2026-09-08) hit a *different* blocker — the Routine's environment token serves only a pinned set of PR-review GraphQL operations and 403s on everything else — fixed by rewriting CLAUDE.md's pickup rules to use REST throughout. A second live fire the same day confirmed the rewrite end to end: claimed an issue, opened a PR via REST, checked for reviews, and merged clean. The mechanics below describe the intended flow but the worker-Routine specifics live in [docs/routines/worker.md § Rules](routines/worker.md#rules), which is current.

The scheduled Claude Code Routine handles the `chore` and `polish` queue. It
uses the same [standing merge policy](../AGENTS.md#agent-workflow-conventions)
as interactive agents and dev-orchestrator. The
[Dependabot workflow](../.github/workflows/auto-merge.yml) handles dependency updates.

Issues referenced below are GitHub Issues, worked through `gh` — see [AGENTS.md § Issue tracking](../AGENTS.md#issue-tracking).

## Routine prompts live in `docs/routines/`, not in the scheduler

Each *scheduled* routine's stored prompt (a Claude Code Routine's `job_config`, or a local scheduled-task `SKILL.md`) is a three-line shim — who the routine is, where the repo checkout is, and which repo doc to follow. The actual rules live in a tracked `docs/routines/<name>.md` (for this worker, [§ Rules](routines/worker.md#rules) in the same file; its shim still names CLAUDE.md's "If you are the scheduled worker routine" heading, which is a one-line pointer there). This is deliberate: instructions duplicated into the scheduler are instructions nobody remembers to update when the workflow changes — see `docs/routines/worker.md` for the incident that motivated it.

Not every file under `docs/routines/` has a scheduler entry, though — `docs/routines/generator.md` (fps-3jj.7, the AI-sourced feature pipeline's candidate generator) is invoked interactively by the owner at batch setup, not on a schedule, so there is no shim for it anywhere. It's still tracked here rather than typed fresh each time, for the same reason as the shimmed ones.

## Issue labels

| Label | Who files | Who works it | Merge path |
|-------|-----------|--------------|------------|
| `chore` | Owner or worker (via spawn_task redirect) | Worker routine | Standing merge policy |
| `polish` | Owner or worker | Worker routine | Standing merge policy |
| `design` | Owner | Owner (interactive) | Standing merge policy |
| `claude-authored` | Applied by worker automatically | — | Identifies worker-opened PRs |

`experiment` doesn't fit the table above — it has no PR path (the runner it triggers never opens
a PR). It marks a candidate-feature issue for the separate local launch routine (fps-3jj.5,
[docs/routines/launch.md](routines/launch.md)), and exists so the chore/polish worker's
`gh issue list --label chore`/`--label polish` queries never claim one and try to implement it in
a cloud container with no data.

## State machine

```
Issue filed (chore/polish)
        │
        ▼
Worker resumes an open PR or picks up the next issue
        │
        ▼
Worker opens or updates the PR and requests review
        │
        ▼
Independent local and Claude reviews pass on the current head,
checks pass, and no human review thread remains open
        │
        ▼
Worker squash-merges the reviewed head and verifies the issue closed
```

For `polish` issues that turn out to need design work:

```
Worker discovers design work needed
        │
        ├─ Relabels issue: polish → design
        ├─ Posts comment: why it needs design + what the question is
        └─ Stops (no code written), moves to next issue in batch
```

## Review response

On each scheduled run the worker checks open `claude-authored` PRs for unresolved review threads before looking for new issues. A thread needs a response if it is unresolved and has no comment starting with `[worker]`.

The worker reads all actionable threads together, makes the changes in one pass, pushes, then replies to each thread:
- `[worker] Done — <one sentence>` for addressed threads
- `[worker] Needs owner input — <question>` for anything ambiguous or requiring a design decision

The worker checks the current head against the standing policy before merging. Human review findings go to the owner. The `[worker]` prefix lets the worker recognize threads it already answered.

## WIP cap

The worker keeps at most **one** open `claude-authored` PR at a time. Before picking up issues, it lists open `claude-authored` PRs with the REST helper in [worker.md § Rules](routines/worker.md#rules), because the routine's token can't use `gh pr list`. If a PR is open, the worker resumes its review and merge checks before starting another issue.

## Pausing the worker

The worker is a scheduled remote Claude Code routine. To pause it:
1. Go to the Claude Code scheduled tasks and disable the routine, **or**
2. Open a PR manually with the `claude-authored` label — the WIP cap will stop the worker from picking up anything.

(It was disabled via option 1 until its re-enable on 2026-09-08 — see the status note at the top of this doc.)

## Spend monitoring

Each worker run (twice daily — `0 9,20 * * *` UTC) uses Sonnet. The one-PR-at-a-time WIP cap (see above) limits spend. Each run that finds no work exits in seconds (cheap). Implement sessions with actual work are estimated at ~$0.10–0.30 per issue depending on complexity.

Monitor spend in the Anthropic console. If costs are unexpectedly high, check whether the worker is getting stuck in retry loops (visible in the routine's run history).

## Override / emergency stop

If a worker PR is causing problems and you need to stop everything immediately:
1. Close all open `claude-authored` PRs.
2. Disable the scheduled routine in Claude Code settings.
3. File a `design` issue describing what went wrong so there's a record.

## Bootstrap sequence

The workflow was set up in this order (so future readers understand the dependency):

1. **Labels + CLAUDE.md + issue templates + PR template + this doc** — landed first, so the worker has conventions to follow from its first run.
2. **CI enrichment** (signal-regression check) — landed second, so CI is informative before the worker starts opening PRs.
3. **Worker routine** — activated last, once the full infrastructure was in place.

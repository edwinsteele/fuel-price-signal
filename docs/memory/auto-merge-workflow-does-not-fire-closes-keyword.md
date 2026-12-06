---
name: auto-merge-workflow-does-not-fire-closes-keyword
description: A PR merged by auto-merge.yml (GITHUB_TOKEN, github-actions[bot]) does NOT auto-close its Closes #N issue. Human/API merges do. This affected the former worker chore merge path. A registered closingIssuesReferences link is not closure — read the issue's state.
metadata:
  type: reference
---

`Closes #<N>` in a PR body is the *entire* mechanism that closes an issue on merge in this repo
post-Beads (docs/routines/worker.md § Rules, "For each PR"; it was in CLAUDE.md until 2026-10-01). **It does not fire when `auto-merge.yml` does the merging.**

`.github/workflows/auto-merge.yml` runs `gh pr merge` with
`GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}`. GitHub deliberately suppresses downstream event
triggering for actions taken with the default `GITHUB_TOKEN`, and the linked-issue auto-close is
one of the things suppressed. The merge succeeds; the issue just stays open.

Observed 2026-09-10, four PRs merged within ~24h, clean contrast:

| PR | merged by | body | issue | auto-closed? |
|---|---|---|---|---|
| #405 | `edwinsteele` | `Closes #376` | #376 | **yes** |
| #402 | `edwinsteele` | `Closes #367` | #367 | **yes** |
| #407 | `edwinsteele` (API merge) | `Closes #403` | #403 | **yes** |
| #406 | `github-actions[bot]` | `Closes #377` | #377 | **NO** |

#377's timeline shows only a `referenced` event from `github-actions[bot]` one second after the
merge — never a `closed` event. It sat open until the owner closed it by hand ~31 minutes later.
One observation of the bot path, but the mechanism is documented GitHub behaviour and the
three-way contrast against human merges is clean. A second bot merge (#409) didn't fire either.

**`closingIssuesReferences` is NOT evidence the issue closed.** On #406 GitHub *registered* the
link — the PR's `closingIssuesReferences` listed #377 — while the issue stayed `open`,
`state_reason: null`. The link and the issue's state are two different pieces of state; only the
issue's own state settles it:

```bash
gh api repos/{owner}/{repo}/issues/<N> --jq '{state, state_reason}'
```

and `gh issue close <N>` if it's still open.

This affected the former worker `chore` path, which used `auto-merge.yml`.
Agent-authored PRs now use the standing merge policy and verify issue closure
after merging. The workflow remains relevant for dependency updates merged with
`GITHUB_TOKEN`.

See also [[github-closes-keyword-substring-match]] for the converse problem of
closing an unintended issue.

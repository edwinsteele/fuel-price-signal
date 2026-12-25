---
name: pr-labels-not-inherited-from-issue
description: A PR for a `design` issue doesn't inherit the label, and signal-regression.yml then silently skips its signal-diff job.
metadata:
  type: reference
---

`.github/workflows/signal-regression.yml` runs `signal-diff` (signal output on fixed
`--as-of` dates, base against PR) only when the **PR itself** carries `design`.
`gh pr create` doesn't copy the issue's labels, so without `--label design` the job reports
`skipped` while everything else is green, and the regression check never ran (PR #424).

Pass `--label design` when opening the PR. `gh pr edit <N> --add-label design` afterwards
also works, because the workflow triggers on `labeled`.

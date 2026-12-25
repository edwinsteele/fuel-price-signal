---
name: run-outputs-live-where-the-run-ran
description: Pipeline inputs and outputs are gitignored, so a worktree has none, or an older session's copy under the same path — read the primary checkout's by absolute path and check which copy you have.
metadata:
  type: reference
---

Long pipeline runs execute in the primary checkout (`~/Code/fuel-price-signal`), while the
session analysing them is usually in a worktree. `fuel_signal.db`, `data/*.parquet`, the
parquet and joblib files under `experiments/batches/` and `experiments/candidates/`, and
every `*.log` are gitignored, so they don't travel:

- **Same path, different file.** Checking a write-up against `analyse.log` gave a screen of
  false MISSING results, because one checkout held the previous session's log. Check the
  mtime, or verify against a tracked artifact or a fresh run.
- **Missing in a fresh worktree.** Copy what the script needs from the primary first. The
  price DB is `fuel_signal.db` at the primary's root; `data/fuel_signal.db` there is an
  empty 0-byte file.

Read the primary by absolute path and edit only in the worktree. If you copy a run's
tracked outputs (`results.json`) into the worktree to commit them, delete the untracked
originals in the primary afterwards, or its next `git pull` is blocked.

---
name: codex-pr-review-integration
description: "Codex findings live in INLINE review comments (pulls/N/comments), and a clean pass can be a bare 👍 — gh pr view shows neither."
metadata:
  type: reference
---

**Codex auto-review is off (owner, 2026-09-29).** Post one `@codex review` comment after
opening the PR and after each push, once per head. Silence after a request means it hasn't
got there yet (typically 2–6 minutes), so don't post again. Silence on a head nobody asked
about means unrequested, not pending.

Claude Code sessions should use the `codex-pr-review` skill, whose `codex-status.sh
<owner/repo> <N>` reads all of this. By hand, check four places:

```bash
# 1. Findings. The review body is boilerplate and carries none.
gh api repos/{owner}/{repo}/pulls/<N>/comments --paginate
# 2. Clean pass as an issue comment: "Codex Review: Didn't find any major issues" (the text
#    after that varies).
gh api repos/{owner}/{repo}/issues/<N>/comments --paginate \
  --jq '.[] | select(.user.login|startswith("chatgpt")) | .body'
# 3. Clean pass as a bare +1 on the PR body: no comment, review or check-run at all.
gh api repos/{owner}/{repo}/issues/<N>/reactions --paginate \
  --jq '.[] | select(.user.login == "chatgpt-codex-connector[bot]") | "\(.created_at) \(.content)"'
# 4. Which commit a review saw.
gh api repos/{owner}/{repo}/pulls/<N>/reviews --paginate \
  --jq '.[] | select(.user.login|startswith("chatgpt")) | .body' | grep -o 'Reviewed commit:.*`'
```

`gh pr view --json reviews,comments` shows neither 1 nor 3. That is how PR #410 was reported
as unreviewed with six P1 findings on it, and #422 as silent when it was clean.

**Check that a verdict is for HEAD.** A pass whose `Reviewed commit` isn't HEAD hasn't seen
your fix. A 👍 carries no sha and persists across pushes, so it counts only if its
`created_at` is later than the push of HEAD.

**Don't filter inline comments by `commit_id`.** It moves forward to HEAD while the comment
is still live, so old findings look new. Use `created_at`; `original_commit_id` stays fixed.
Some findings have `line: null` and are easy to miss.

**A finding's qualifiers matter.** On #410 Codex said to derive the routing date "(separately
from any freshness reference date)". The parenthetical was dropped, the two dates were
collapsed, and it came back as a bug. Work out what a qualifier is for before ignoring it.

A comment saying "To use Codex here, create an environment for this repo" means the repo has
no Codex cloud environment. It isn't a review.

Codex's review rules are in [AGENTS.md § Code review](../../AGENTS.md#code-review), under a
32 KiB cap, so keep them short there.

---
name: api-contract-byte-identical-copy-wording-trap
description: fuel-price-signal-app vendors docs/api-contract.md byte-for-byte, so "this repo"/"here"/"this copy" is true in at most one of the two homes.
metadata:
  type: project
---

`docs/api-contract.md` is canonical here and `fuel-price-signal-app` vendors it
byte-for-byte, so a sentence that refers to its own location is false in one of the two
checkouts. "This copy is the source of truth … app status is not tracked here" was wrong
twice over when read from the app repo.

When editing that file, name repos explicitly (`` `fuel-price-signal` ``,
`` `fuel-price-signal-app` ``) or say "this document"; never "this repo", "that repo",
"here" or "this copy".

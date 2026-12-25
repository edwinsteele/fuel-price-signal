---
name: api-contract-generated-at-not-an-identity
description: The iOS client's date decoding rejects fractional seconds outright — don't close the same-second generated_at race by adding sub-second precision.
metadata:
  type: project
---

`docs/api-contract.md` § "Storage of the precomputed blob" documents a race: two cache
writes in the same second share a `generated_at`, so a client can't tell them apart.

**Don't fix it by widening `generated_at` to milliseconds.** The iOS client
(`fuel-price-signal-app`, `SignalClient`) accepts only whole-second ISO 8601, and a test
there pins that. A value like `22:04:13.472+10:00` fails every decode on both endpoints
at once, for every client. The same goes for any other timestamp put on the wire.

A timestamp isn't an identity. To close the race, add a new field (a cache row id or
write counter) for clients to compare, which is a contract version change.

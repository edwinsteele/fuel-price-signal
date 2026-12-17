---
name: signal-cache-format-versioning
description: The signal cache decoder accepts versions 1 and 2. An incompatible payload change needs a format bump and an explicit decision about which older versions to keep reading.
metadata:
  type: reference
---

`fuel_signal/api_v1.py`'s `_encode_signal_payload`/`_decode_signal_payload` hand-index every
field of `SignalPayload` (and its nested `CycleState`/`CombinedVerdict`/`SignalEvaluation`)
when writing and reading the JSON blob in `db.signal_cache.payload_json`. A reader that
expects a renamed field or a new required field can fail on an older row. A writer
that removes a field can also break an older reader on rollback. See
[[signal-payload-day-stable-boundary]] for the payload boundary.

A `signal_cache` row persists across a `git pull` and Waitress restart. After a
deployment, the previous row remains until a successful
`fuel_signal.generate_signal_cache` run overwrites it.

The mitigation (added in review on PR #425, same day as the endpoints themselves):

- `encode_cache_entry` stamps a `"version": _CACHE_FORMAT_VERSION` key (see the constant in `api_v1.py`; it was `1` when the endpoints were created).
- `decode_cache_entry` currently accepts version `1` and `_CACHE_FORMAT_VERSION` (`2`).
  It raises `ValueError` for an unsupported version, and a missing or malformed field can
  still raise `KeyError` or `TypeError` in an accepted version.
- `inspect.py`'s `_load_signal_cache` catches `(KeyError, TypeError, ValueError)` around the
  decode call and treats it as "not generated" — the documented `HTTP 503`, not a bare 500.

**For an incompatible payload change**, bump `_CACHE_FORMAT_VERSION` in
`fuel_signal/api_v1.py` and review the decoder's accepted versions in the same change.
With today's tuple, bumping the constant to `3` alone would keep accepting `1`
and drop `2`. Keep an older version only if the decoder can read its payload
correctly. A compatible field addition with a default can keep the current
version. If a deployed reader rejects its cached row, run `generate_signal_cache`
again to write a row in the current format.

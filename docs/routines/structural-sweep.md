# Fuel Price Signal structural sweep

This is a propose-only pilot for production Python code. Record evidence and a
recommendation; do not change application code as part of a sweep measurement.
Oikonomos owns central enrollment and scheduling.

## Source roots

Measure `fuel_signal`. The 41 Python modules and hand-written templates there
are production source. Snapshots, TGP data, experiments, pipeline artifacts and
tests are outside this root. Read `tests/` only to identify the nearest regression
test for a candidate; never pass it to a churn, complexity or ranking command.
The profile needs no exclusions.

## Measurements

Run from the checkout root. Put command output in a private temporary directory
outside the checkout. Record the observation time in Australia/Sydney and the
revision from `git rev-parse HEAD`; keep that revision fixed for the sample.
Record `git --version`, `ripwire --version` and `uvx lizard --version` too.
Preserve a nonzero exit or timeout as evidence, rather than treating partial
output as a completed measurement.

**History check, before any count:** Run `git rev-parse --is-shallow-repository`.
If it prints `true`, run
`git fetch --shallow-since=<observation date minus 120 days, YYYY-MM-DD> origin main`
in this checkout. Check every SHA in `git rev-parse --git-path shallow` with
`git log -1 --format=%cI <sha>`. Each committer date must be earlier than
`TZ=Australia/Sydney date -v-90d +%F` on macOS (or
`TZ=Australia/Sydney date -d '90 days ago' +%F` on GNU/Linux). If any boundary
is still inside the window, stop this sample there and record incomplete
history as the reason. A later sample may
start only after the checkout has sufficient history and repeats this check
before any count; do not resume a stopped sample's collection.

| Measure | Command | Timeout |
| --- | --- | --- |
| Required 90-day source churn | `git log --since=90.days --name-only --format= -- fuel_signal` | 30 seconds |
| Structural ranking | `ripwire fuel_signal --hotspots --since=90.days --limit=10 --legend=compact` | 60 seconds |
| Function complexity | `uvx lizard fuel_signal/` | 60 seconds |
| Function history for each shortlisted range | `git log -L <start>,<end>:<path> --since=90.days --format=%H`; keep only full 40-hex SHA lines and count distinct values | 30 seconds per range |

For churn, remove blank lines and count occurrences per source path. Ripwire
shortlists files; if it fails or is unavailable, use the top five files by
90-day churn. Lizard reports each function's CCN and `name@start-end@path`
range. Take the highest-CCN function in each of `inspect.py` (among `/api/v1`
handlers), `api_v1.py`, `generate_signal_cache.py`, `signal.py` and `cycle.py`,
then one in each of the top five ranked files not already covered. Trace each
range with Git; file churn is not a function touch count. Read the resulting
functions and nearby tests before proposing a single-PR improvement. A sample
row must stay under `fuel_signal/` and use repository-relative paths. If the
required history check or source-root check fails, stop with zero proposals.

## Backlog gate

The gate reads the repo, source root and tracker from
[`structural-sweep.toml`](structural-sweep.toml). An open direct child of
[Fuel Price Signal structural sweep backlog #466](https://github.com/edwinsteele/fuel-price-signal/issues/466)
defers a future scheduled measurement. The propose-only pilot files no child
under #466; keep its evidence outside this backlog. A later writer or schedule
activation requires its own rollout.

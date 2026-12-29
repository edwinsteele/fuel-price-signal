"""Reproducible station-universe sampling for the realised arbiter (fps-nas).

`run_paired_realised_backtest` grades every candidate by replaying a tank walk
over `station_codes`, and every caller so far has left that argument `None` — so
`experiments/lib/realised.py` resolves it to `fuel_signal.config.PREFERRED_STATIONS`,
the owner's five commute stations. `experiments/pipeline/noise_floor.py` threads
it the same way, so the noise band each candidate is graded against is five
stations too. The whole arbiter is therefore ~92 independent decisions per run
(fps-e6i), and no feature in `experiments/results.csv` history has ever delivered
0.5 c/L on its own.

This module supplies the missing half of "grade on a broad Sydney sample, report
at the five": a **declared, reproducible** rule for which stations the broad
sample contains. It only picks station codes — it does not change how anything
is scored, and it has no opinion on which population should grade candidates.
That decision is fps-nas's to record once both CPLs have been measured.

Two properties the sampling rule has to have, because the arbiter's economics are
path-dependent:

*Reproducibility.* `aggregate_backtest` pools spend and litres over whatever list
it is handed, so a universe that is not byte-reproducible from its recorded spec
makes two runs incomparable for a reason unrelated to the feature under test.
Everything here is a pure function of `UniverseSpec` plus the frozen DB.

*Continuity.* `aggregate_backtest` SILENTLY SKIPS a station with no price data in
the window, and `run_backtest` clamps a dry tank rather than failing, so a station
with a long dark span does not announce itself — it just contributes fewer, and
differently-timed, litres. Hence the `min_coverage` gate: a broad universe must not
smuggle in a reweighting of the pool alongside its extra resolution.

*Continuity is not liveness, and the gate only buys the first.* `fuel_signal/fill.py`
forward-fills any gap of `MAX_GAP_FILL_DAYS = 28` or less into `daily_prices` and
leaves longer ones unfilled (trail-fill to `end_date` is capped the same way), so a
presence count sees ONLY dark spans longer than 28 days. Everything shorter is a
stale price the replay trades on as if live — up to 27 consecutive days, since the
cap is on the interval between observations. This is the dominant regime, not an
edge case: measured over batch1's 14-fold span, the OBSERVED share of replayed days
(the complement — `observed_fraction_median` below) is 0.3365 at the five and 0.3212
across the 599-station span-gated pool, i.e. roughly two-thirds of every replayed day
is forward-filled in both. The longest filled run maxes at 26 and 27 days respectively.

Quote those figures with the population attached, because "the broad pool" now names
three different things and they do not agree: 0.3212 across the 599 stations the SPAN
gate admits, 0.3325 across the 410 that survive the WINDOW gate, and 0.3341 for an
n=200 draw from that 410. The spread is small (0.013) but it is not noise — it has a
direction. The window gate removes the worst-covered stations, and those are
disproportionately the stalest, so gating on coverage incidentally improves median
staleness. The two axes are correlated in the helpful direction; neither is a proxy
for the other.

A THIRD axis, and the one that matters most: `daily_prices` coverage is the REPLAY
axis (what `aggregate_backtest` / `run_backtest` can walk) — it is NOT a proxy for
whether the ML feature pipeline actually emits a row there, and the two disagree
badly on exactly the folds that matter (#387). `fill.py` forward-fills a `daily_prices`
gap of up to `MAX_GAP_FILL_DAYS = 28` days, so a filled gap that short is invisible to
anything reading `daily_prices` — including `fuel_signal.labels`'s calendar-gap mask,
the mechanism `compute_features` / `assemble_feature_rows` build on. What the mask DOES
see is a gap that remains MISSING from `daily_prices` after filling (longer than
`MAX_GAP_FILL_DAYS`, or past `fill.py`'s trail-fill horizon) — around one of those it
strips `horizon_days` (7) days before, and `lookback_days` (90) days after, far wider
than the hole itself (a row needs 90 real days behind it and 7 ahead, so the 7 days
before the hole lose their forward window and the 90 after it lose their lookback). Measured on batch1's frozen artifacts: both Blue Mountains
stations sit at 0.96 `daily_prices` coverage in fold 1 — a station-window that DOES
still carry an unfilled gap — and have ZERO feature rows there; station 414 is at 1.00
coverage in fold 8 with only 8. A coverage gate, however strict, cannot see this — the
1-in-20 missing day it tolerates at 0.90 min_coverage can, by itself, blank out a whole
90+7-day stretch of feature rows around it.
Measured, never filtered — the same policy as `observed_fraction_*` above:
`describe_universe` reports `worst_window_label_fraction`, the calendar-gap-mask
analogue of `worst_window_coverage`, for BOTH populations. It counts rows
`fuel_signal.labels.assemble_training_rows` would keep, which upper-bounds the true
`assemble_feature_rows` row count (`compute_features` can drop further rows for
NETWORK-wide reasons — a missing `CycleDetector` peak pair, an absent Sydney average —
that this metric does not model). The bound does not blunt the headline case: a
subset of zero is zero, so fold 1's zero reads as zero here too.

Two consequences, and they point opposite ways. The gate is not overclaiming about
darkness — it is simply silent about staleness, which is PRE-EXISTING and unchanged by
this module: the arbiter has always replayed two-thirds forward-filled days. But a
wider universe does shift the tail — 64.8% of the broad pool carries a >= 21-day filled
run against 40% of the five, even though the medians sit within 1.02x. `describe_universe`
therefore reports `observed_fraction_*` for BOTH populations, so a homogeneity read can
see the difference rather than assume it away. Measured, reported, never filtered on —
the same policy `flips.StationPriceSource.is_observed` already sets for the regret
ledger ("used only to count and report the dark days, never to drop a fill").

Deliberate non-goals:

* **Universes at different `n` are not nested.** Largest-remainder allocation is
  not monotone in `n`, so a station in the 50-station sample can be absent from
  the 200-station one. Do not read a difference between two sizes as a pure
  sample-size effect without checking the two lists.
* **No `include`/`exclude` hooks.** The homogeneity question fps-nas asks is
  answered by measuring two SEPARATE populations (the five, and a broad sample)
  and reading each delta against its own noise — never by differencing them
  (`feedback_disjoint_basket_comparison`: two disjoint baskets share no
  denominator). Forcing the five into the broad sample would blur exactly the
  comparison the bead exists to make.
"""
from __future__ import annotations

import hashlib
import math
import random
import sqlite3
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import inspect
from datetime import date, timedelta
from fractions import Fraction

from fuel_signal.dates import date_to_int
from fuel_signal.labels import assemble_training_rows
from fuel_signal.postcode_council import SYDNEY_METRO_COUNCILS

#: `assemble_training_rows`'s own `lookback_days`/`horizon_days` defaults, read via
#: introspection rather than copied as literals — a copy would silently drift from the
#: real defaults if `labels.py` ever changed them, which is exactly the class of trap
#: `_window_label_rows` needs to NOT have: its envelope query below must always bound
#: exactly as wide as the calendar-gap mask it feeds actually needs.
_LABEL_PARAMS = inspect.signature(assemble_training_rows).parameters
_LABEL_LOOKBACK_DAYS: int = _LABEL_PARAMS["lookback_days"].default
_LABEL_HORIZON_DAYS: int = _LABEL_PARAMS["horizon_days"].default

#: Minimum fraction of days in the evaluation span on which a station must have a
#: `daily_prices` row to enter a sampled universe. 0.90 is not tuned — it is the
#: loosest gate that still excludes the one KNOWN long-outage station among the
#: five preferred (station 414, BP Valley Heights, 0.718 across batch1's 14-fold
#: span; see `project_preferred_station_outages`). Read that the other way round
#: and it is the caveat this constant carries: the REFERENCE population is not
#: itself homogeneous on coverage, so a broad sample gated at 0.90 differs from
#: the five on an axis unrelated to any candidate feature. Report the coverage
#: distribution of both populations (`describe_universe`) rather than assuming it
#: away.
#:
#: Plainly: this gates REPLAY continuity (`daily_prices`, what `aggregate_backtest`
#: walks) and NOTHING ELSE. It is not, and must not be read as, a proxy for whether
#: the ML feature pipeline emits a row there — the two disagree badly on exactly the
#: folds that matter (#387; see the module docstring's third axis and
#: `describe_universe`'s `worst_window_label_fraction`).
DEFAULT_MIN_COVERAGE = 0.90

#: Maximum fraction of a station's CLASSIFIED days inside the span on which it may
#: be labelled Sticky. A Sticky station's price does not track the cycle, so there
#: is no timing for a decision-timing feature to improve there — its rows dilute a
#: delta without being able to carry one. This matches the exclusion the LGA and
#: brand aggregates already apply throughout `fuel_signal/features.py`, and it is
#: cheap: on batch1's frozen DB only 15 of 716 classified stations sit above 0.50.
#: All five preferred stations are at or below 0.017, so the gate does not open a
#: gap between the two populations.
DEFAULT_MAX_STICKY_FRACTION = 0.50

#: The one fuel this module can speak about, and NOT a parameter. Two reasons, and
#: the second is the load-bearing one. (a) The arbiter only ever replays E10:
#: `load_history` pins `db.fuel_type_id(conn, "E10")` and `db.get_daily_prices`
#: defaults to it, so a universe gated on another fuel would gate on prices no
#: backtest reads. (b) `station_class` carries NO fuel dimension — it records
#: whatever fuel `classify_range` last ran with (E10 by default) — so a per-spec
#: fuel would have made the coverage gate and the Sticky gate silently describe
#: different fuels for the same station. A knob that cannot be honoured by half the
#: query it configures is worse than no knob (fps-nas, PR #361 review).
ARBITER_FUEL_CODE = "E10"


class UniverseTooSmall(ValueError):
    """Raised when fewer than `n` stations pass the eligibility gates.

    Deliberately an error rather than a silent "return what there is": the point
    of a wider universe is a stated resolution, and quietly grading on 43 stations
    when the spec said 200 misstates it in the direction that flatters the result.
    """


@dataclass(frozen=True)
class EligibleStation:
    """One station that passed every gate, with the measurements that passed it."""

    station_code: int
    council: str
    brand: str | None
    coverage: float
    sticky_fraction: float
    #: Lowest per-window coverage across `spec.windows`, or None when the spec gates
    #: on the span only. The number the span figure hides: a station can sit at 0.900
    #: over 1150 days and still be entirely dark for one 90-day val window.
    worst_window_coverage: float | None = None


@dataclass(frozen=True)
class UniverseSpec:
    """Every KNOB that shapes a sampled universe. Stamp this into a run's meta.

    It is deliberately NOT "everything that determines the universe" (an earlier
    draft of this docstring claimed that and was wrong — PR #361 review finding 2).
    The universe is a function of this spec AND the vintage of `daily_prices`, which
    is a rebuilt derived table: `fuel_signal/fill.py::fill_all` DELETEs and rebuilds
    it, forward-filling gaps up to `max_gap_days` and trailing-filling to `end_date`.
    So the eligible pool over a FIXED historical span moves when late raw prices make
    an old gap fillable, when `--max-gap-days` changes, or simply when `fill` runs on
    a later day. Two runs can stamp byte-identical specs and have drawn different
    universes. Two mitigations, and you want both:

    * Sample against a FROZEN batch DB (`experiments/pipeline/batch_freeze.py` copies
      `fuel_signal.db` into the batch dir and stamps `source_db` / `snapshot_date` /
      `frozen_at` in `freeze.json`). This is what an fps-nas run does, and it pins the
      vintage properly.
    * Stamp `eligible_pool_digest(conn, spec)` beside the spec. It hashes the pool the
      gates actually admitted, so a moved DB shows up as a changed digest even if the
      spec is identical.

    `seed` is required and has no default on purpose: it must be a recorded choice,
    and it must not silently collide with the FIT seed a run also carries (nothing
    breaks if they are equal, but a reader comparing two runs should never have to
    wonder whether "42" meant the sampler or the model).

    `councils=None` means `SYDNEY_METRO_COUNCILS` — the "broad Sydney sample" the
    bead asks for. Pass an explicit tuple to sample within a narrower geography.

    `windows` is the list of (start, end) validation windows the universe will
    actually be replayed through — for an fps-nas run, the val window of every outer
    fold. **Pass it.** The coverage gate's whole justification is per-window
    (`aggregate_backtest` silently skips a station whose window CPL is NaN, and
    `run_backtest` clamps a dry tank), but a span-level threshold cannot see a dark
    run shorter than the span: over a 1250-day span a station can be dark for 125
    consecutive days — longer than a whole 90-day val window — and still sit at
    exactly 0.900.

    That is not a theoretical gap. Measured on batch1's real 14-fold geometry
    (2021-11-05 .. 2025-04-17), requiring `min_coverage` in EVERY window instead of
    across the span drops **189 of 599** stations — a third of the pool the span gate
    admits has at least one badly-covered fold. 410 stations still survive, ~82x the
    incumbent five, so the resolution argument is untouched by the stricter gate.

    The sharpest case is the reference population itself. Station 414's per-fold
    coverage vector is `[0.96, 1.00, 1.00, 0.33, 0.00, 0.00, 0.10, 1.00 x7]`: folds 5
    and 6 are ENTIRELY dark and folds 4 and 7 are barely covered, so four of fourteen
    folds are unusable and the five-station arbiter is a FOUR-station instrument across
    two of them. `aggregate_backtest` skips those cells silently. This is a fact about
    the incumbent arbiter, not about this module — but it is the reason the gate exists,
    and it was invisible to the span figure (414 reads 0.742 there, which looks merely
    thin rather than absent).

    Leaving `windows` as `None` keeps span-only behaviour and is only appropriate
    when no replay is involved — nothing in a span-gated result can rule out a dark
    window (PR #361 review finding 1).
    """

    n: int
    seed: int
    start_date: str
    end_date: str
    min_coverage: float = DEFAULT_MIN_COVERAGE
    max_sticky_fraction: float = DEFAULT_MAX_STICKY_FRACTION
    councils: tuple[str, ...] | None = None
    windows: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"UniverseSpec.n must be >= 1; got {self.n}.")
        if not 0.0 < self.min_coverage <= 1.0:
            raise ValueError(
                f"UniverseSpec.min_coverage must be in (0, 1]; got {self.min_coverage}."
            )
        if not 0.0 <= self.max_sticky_fraction <= 1.0:
            raise ValueError(
                "UniverseSpec.max_sticky_fraction must be in [0, 1]; got "
                f"{self.max_sticky_fraction}."
            )
        # date.fromisoformat also rejects a malformed string — a silently-misparsed
        # bound would move the coverage denominator without moving the numerator.
        start, end = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
        if start > end:
            raise ValueError(
                f"UniverseSpec start_date {self.start_date} is after end_date {self.end_date}."
            )
        if self.councils is not None and not self.councils:
            raise ValueError(
                "UniverseSpec.councils=() selects nothing; pass None for all Sydney metro "
                "councils, or a non-empty tuple."
            )
        if self.windows is not None:
            if not self.windows:
                raise ValueError(
                    "UniverseSpec.windows=() gates on nothing; pass None for a span-only "
                    "gate, or a non-empty tuple of (start, end) pairs."
                )
            for w_start, w_end in self.windows:
                ws, we = date.fromisoformat(w_start), date.fromisoformat(w_end)
                if ws > we:
                    raise ValueError(f"UniverseSpec window {w_start}..{w_end} starts after it ends.")
                if ws < start or we > end:
                    # A window outside the span would be gated against dates the span
                    # query never looked at, so the two gates would disagree silently.
                    raise ValueError(
                        f"UniverseSpec window {w_start}..{w_end} falls outside the span "
                        f"{self.start_date}..{self.end_date}."
                    )

    @property
    def resolved_councils(self) -> tuple[str, ...]:
        """The council allow-list actually applied, sorted (never `None`)."""
        return tuple(sorted(self.councils if self.councils is not None else SYDNEY_METRO_COUNCILS))

    @property
    def span_days(self) -> int:
        """Inclusive calendar length of the span — the coverage denominator."""
        return (date.fromisoformat(self.end_date) - date.fromisoformat(self.start_date)).days + 1

    def gates_dict(self) -> dict:
        """JSON-safe stamp of the ELIGIBILITY half only — no `n`, no `seed`.

        `describe_universe` stamps this rather than `as_dict()`: it characterises a
        list it was handed, which may be an exogenous population (the five preferred
        stations) that no draw produced. Stamping `n`/`seed` there would record a draw
        that never happened, in exactly the block a later reader diffs (PR #361 review
        finding 4).
        """
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "span_days": self.span_days,
            "min_coverage": self.min_coverage,
            "min_days": _min_days(self.min_coverage, self.span_days),
            "max_sticky_fraction": self.max_sticky_fraction,
            "councils": list(self.resolved_councils),
            "fuel": ARBITER_FUEL_CODE,
            "windows": [list(w) for w in self.windows] if self.windows else None,
            "coverage_gated_per_window": self.windows is not None,
        }

    def as_dict(self) -> dict:
        """JSON-safe stamp of the whole spec. `councils` is RESOLVED, not `None`."""
        return {
            **self.gates_dict(),
            "n": self.n,
            "seed": self.seed,
            "stratify_by": "council",
            # Stated as the PROPERTY, not as a mechanism: `allocate_by_stratum` has no
            # cap step and argues one would be unreachable, so "capped at stratum size"
            # (the earlier wording) described code that does not exist.
            "allocation": "proportional (largest remainder); never exceeds a stratum's size",
        }


def _min_days(min_coverage: float, span_days: int) -> int:
    """Smallest priced-day count that satisfies `coverage >= min_coverage`, exactly.

    Via `Fraction(str(...))`, not float arithmetic. `min_coverage * span_days` is a
    binary-float product and can land a hair ABOVE the exact decimal, which silently
    turns the documented inclusive boundary into an exclusive one: `0.56 * 25` is
    14.000000000000002, so a station with exactly 0.56 coverage over a 25-day span was
    REJECTED. Affects 0.54, 0.55, 0.56, 0.67, 0.68 and 0.81 among two-decimal values;
    the 0.90 default happens to be exact, which is why the boundary test did not catch
    it (PR #361 review finding 5). `str()` on the float gives the shortest round-tripping
    decimal, so a literal like 0.56 parses back to exactly 56/100.
    """
    return math.ceil(Fraction(str(min_coverage)) * span_days)


def _placeholders(values: Sequence) -> tuple[str, list]:
    """('?,?,…', list) for a SQL IN clause, in the CALLER'S order.

    Not `fuel_signal.db._in_clause`, which sorts its values — deliberately named
    differently so the two can't be mistaken for each other.

    An earlier version of this docstring justified the duplication by claiming "order
    matters here: `describe_universe` reports on the list it was handed". That was
    false, and is the exact pattern this repo has scar tissue for — a docstring
    certifying behaviour the code does not have (PR #361 review finding 8).
    `describe_universe` sorts its codes BEFORE calling this, every call site feeds a
    dict comprehension keyed by station_code or an already-sorted council list, and
    nothing downstream reads the bound-parameter order. `db._in_clause` would return
    identical results at all of them. What this helper actually buys is not depending
    on another module's private for a four-line builder, and somewhere to put the
    note below; the order it happens to preserve is incidental, and no caller may
    start relying on it without saying so here.

    The returned string is `?` characters and commas ONLY — it is derived from
    `len(values)`, never from the values themselves — so f-string-ing it into a
    query interpolates no data. Every value travels as a bound parameter, the same
    shape `fuel_signal/db.py` and `fuel_signal/backtest.py` already use for IN
    clauses. Static scanners flag the f-string regardless; that is a false positive
    here, and this note is the answer to it.
    """
    return ", ".join(["?"] * len(values)), list(values)


#: Reasons a station can fail eligibility, in the order the gates are applied.
GATE_COUNCIL = "council"
GATE_COVERAGE_SPAN = "coverage_span"
GATE_COVERAGE_WINDOW = "coverage_window"
GATE_UNCLASSIFIED = "unclassified"
GATE_STICKY = "sticky"


def _window_coverage(
    conn: sqlite3.Connection, spec: UniverseSpec, codes: Sequence[int]
) -> dict[int, list[tuple[int, int]]]:
    """Per-station `(priced_days, window_days)` for each of `spec.windows`, in order.

    Returns COUNTS, not ratios, because the gate must not invent a second way of
    asking the same question. `_min_days` exists so the span gate compares integers
    (`count >= ceil(Fraction(str(min_coverage)) * days)`) rather than a float product;
    a window gate written as `count / w_days < min_coverage` would be a different
    mechanism reaching the same decision, and the two could disagree at exactly the
    boundary `_min_days` was introduced to fix. Empirically they did NOT — the review
    checked ten boundary cases through both paths and got ten identical answers,
    because `count / w_days` and `float(min_coverage)` are correctly-rounded doubles
    of the same exact rational and land on the same value. But that equivalence holds
    only while BOTH sides stay a single correctly-rounded operation: give either an
    intermediate multiply and it breaks silently, taking the documented
    `windows=((start, end),)` escape hatch with it. So there is one mechanism, and
    callers divide only to REPORT (PR #361 review, sign-off round).

    One query per window rather than one clever grouped query: 14 windows is nothing,
    and a station absent from a window's result set has 0 days there, which a GROUP BY
    over a union would silently omit instead of reporting — the same silent-skip class
    as the bug the window gate exists to fix. Measured linear: 1.43s at one window to
    1.61s at fourteen, flat ~0.02s marginal.
    """
    if not spec.windows or not codes:
        return {}
    code_ph, code_vals = _placeholders(list(codes))
    out: dict[int, list[tuple[int, int]]] = {int(c): [] for c in codes}
    for w_start, w_end in spec.windows:
        w_days = (date.fromisoformat(w_end) - date.fromisoformat(w_start)).days + 1
        counts = dict(
            conn.execute(
                f"""SELECT dp.station_code, COUNT(DISTINCT dp.price_date)
                      FROM daily_prices dp
                      JOIN fuel_types f ON f.id = dp.fuel_type_id
                     WHERE f.code = ?
                       AND dp.price_date BETWEEN ? AND ?
                       AND dp.station_code IN ({code_ph})
                     GROUP BY dp.station_code""",
                [ARBITER_FUEL_CODE, date_to_int(w_start), date_to_int(w_end), *code_vals],
            )
        )
        for code in out:
            out[code].append((counts.get(code, 0), w_days))
    return out


def _fails_any_window(spec: UniverseSpec, windows: Sequence[tuple[int, int]]) -> bool:
    """True if any window falls below `min_coverage`, by the SPAN gate's own rule."""
    return any(count < _min_days(spec.min_coverage, days) for count, days in windows)


def _worst_window_coverage(windows: Sequence[tuple[int, int]]) -> float | None:
    """Lowest per-window coverage ratio — reporting only, never a gate input."""
    return min(count / days for count, days in windows) if windows else None


def _window_label_rows(
    conn: sqlite3.Connection, spec: UniverseSpec, codes: Sequence[int]
) -> dict[int, list[tuple[int, int]]]:
    """Per-station `(label_row_count, window_days)` for each of `spec.windows`, in order.

    The feature-row-availability analogue of `_window_coverage` (#387) — same shape,
    a different table. `daily_prices` coverage counts REPLAY days; this counts days
    `fuel_signal.labels.assemble_training_rows` would actually keep a row for, which
    is the axis the WFCV screen and `extra_feature_provider` need and the one
    `min_coverage` cannot see (see the module docstring).

    Deliberately `labels.assemble_training_rows`, not `features.assemble_feature_rows`:
    the label pass needs only `daily_prices` for the stations in `codes`, so it stays a
    single cheap query plus per-station numpy work — the same cost class as everything
    else in this leaf module. The feature pass additionally needs a network-wide
    `CycleDetector` and Sydney/LGA/brand averages, which this module has no other reason
    to import. The label-row count is therefore an UPPER BOUND on the true feature-row
    count, not an exact match — `compute_features` can still drop a row the label pass
    kept, for reasons that are network-wide rather than per-station (no cycle-detector
    peak pair yet, no Sydney average that day). That gap cannot turn a real zero into a
    nonzero here: a subset of zero label rows is zero feature rows too, which is the
    case this metric exists to catch.

    Uses `assemble_training_rows`'s DEFAULT `threshold_cents`/`percentile_pct` — the same
    defaults `fuel_signal.labels`'s own CLI and `assemble_feature_rows` use — because this
    reports on the pipeline AS RUN, not a hypothetical differently-configured one.
    `lookback_days`/`horizon_days` are also its defaults, but READ rather than left
    implicit (`_LABEL_LOOKBACK_DAYS`/`_LABEL_HORIZON_DAYS`), because this function also
    needs their VALUES to size the query below.

One `assemble_training_rows` call PER STATION, each over the EXPANDED ENVELOPE
    `min(window starts) - lookback_days` .. `max(window ends) + horizon_days`, not the
    station's full history and not the bare span: the calendar-gap mask needs real
    lookback/horizon days around every date whose label survives, which can fall OUTSIDE
    `spec.windows` (even outside `spec`'s span, at its very edges) — querying only the
    windows themselves would manufacture gaps at their boundaries that are an artifact of
    the query, not the data.

    Per-station, not one call for all of `codes`: a single call across a 410-station
    universe would concatenate every station's label rows into one DataFrame and hold
    it resident alongside whatever the caller (e.g. `homogeneity.py`, already holding an
    ~800k-row feature frame) is doing with the result — exactly the raw-row-materialization
    shape `AGENTS.md`'s memory section warns can OOM Viking, merely moved to a shorter date
    range rather than removed. Counting one station's label rows at a time and discarding
    its frame immediately bounds the resident label data to one station's rows (at most a
    few thousand), never all of `codes`'s at once. `windows` in a real run numbers in the
    tens (outer folds), so N per-station queries costs a loop, not an architecture change —
    unlike the AGENTS.md-documented streaming-bucket rewrite, which exists for a caller
    scanning thousands of OVERLAPPING trailing windows and would be overkill here.
    """
    if not spec.windows or not codes:
        return {}
    codes = [int(c) for c in codes]
    envelope_start = (
        min(date.fromisoformat(w_start) for w_start, _ in spec.windows)
        - timedelta(days=_LABEL_LOOKBACK_DAYS)
    ).isoformat()
    envelope_end = (
        max(date.fromisoformat(w_end) for _, w_end in spec.windows)
        + timedelta(days=_LABEL_HORIZON_DAYS)
    ).isoformat()
    window_days = [
        (date.fromisoformat(w_end) - date.fromisoformat(w_start)).days + 1
        for w_start, w_end in spec.windows
    ]
    out: dict[int, list[tuple[int, int]]] = {}
    for code in codes:
        station_labels = assemble_training_rows(
            conn,
            station_codes=[code],
            lookback_days=_LABEL_LOOKBACK_DAYS,
            horizon_days=_LABEL_HORIZON_DAYS,
            start_date=envelope_start,
            end_date=envelope_end,
        )
        dates = station_labels["price_date"]
        out[code] = [
            (int(((dates >= w_start) & (dates <= w_end)).sum()), w_d)
            for (w_start, w_end), w_d in zip(spec.windows, window_days, strict=True)
        ]
    return out


def _worst_window_label_fraction(windows: Sequence[tuple[int, int]]) -> float | None:
    """Lowest per-window label-row-availability ratio — reporting only, never a gate
    input (#387). The `_worst_window_coverage` of the feature-row axis.
    """
    return min(count / days for count, days in windows) if windows else None


def gate_failures(
    conn: sqlite3.Connection, spec: UniverseSpec, station_codes: Sequence[int]
) -> dict[int, list[str]]:
    """Which of `spec`'s gates each supplied station fails, by name. {} entries omitted.

    Named reasons, not a set-difference against the eligible pool: the field exists to
    carry a specific caveat (station 414's 0.718 coverage) into a run's meta.json, and
    a bare "failed the gates" cannot be told apart from a station that merely sits
    outside a narrowed `councils` list (PR #361 review finding 3).
    """
    codes = [int(c) for c in station_codes]
    if not codes:
        return {}
    code_ph, code_vals = _placeholders(codes)
    start_int, end_int = date_to_int(spec.start_date), date_to_int(spec.end_date)
    min_days = _min_days(spec.min_coverage, spec.span_days)
    allowed = set(spec.resolved_councils)

    councils = {
        int(code): council
        for code, council in conn.execute(
            f"SELECT station_code, council FROM stations WHERE station_code IN ({code_ph})",
            code_vals,
        )
    }
    priced_days = dict(
        conn.execute(
            f"""SELECT dp.station_code, COUNT(DISTINCT dp.price_date)
                  FROM daily_prices dp
                  JOIN fuel_types f ON f.id = dp.fuel_type_id
                 WHERE f.code = ? AND dp.price_date BETWEEN ? AND ?
                   AND dp.station_code IN ({code_ph})
                 GROUP BY dp.station_code""",
            [ARBITER_FUEL_CODE, start_int, end_int, *code_vals],
        )
    )
    sticky = dict(
        conn.execute(
            f"""SELECT station_code, AVG(CASE WHEN class = 'Sticky' THEN 1.0 ELSE 0.0 END)
                  FROM station_class
                 WHERE snapshot_date BETWEEN ? AND ? AND station_code IN ({code_ph})
                 GROUP BY station_code""",
            [start_int, end_int, *code_vals],
        )
    )
    per_window = _window_coverage(conn, spec, codes)

    failures: dict[int, list[str]] = {}
    for code in codes:
        reasons: list[str] = []
        if councils.get(code) not in allowed:
            reasons.append(GATE_COUNCIL)
        if priced_days.get(code, 0) < min_days:
            reasons.append(GATE_COVERAGE_SPAN)
        if spec.windows and _fails_any_window(spec, per_window.get(code, [])):
            reasons.append(GATE_COVERAGE_WINDOW)
        if code not in sticky:
            reasons.append(GATE_UNCLASSIFIED)
        elif sticky[code] > spec.max_sticky_fraction:
            reasons.append(GATE_STICKY)
        if reasons:
            failures[code] = reasons
    return failures


def eligible_stations(
    conn: sqlite3.Connection,
    spec: UniverseSpec,
    *,
    restrict_to: Sequence[int] | None = None,
) -> list[EligibleStation]:
    """Every station passing `spec`'s gates, sorted by station_code.

    Gates, in the order a rejected station fails them:

    1. `stations.council` is non-NULL and in `spec.resolved_councils`.
    2. Distinct `daily_prices` dates for `ARBITER_FUEL_CODE` inside the span >=
       `_min_days(min_coverage, span_days)` — an exact integer, not a float product.
    3. When `spec.windows` is set, that same `min_coverage` in EVERY window. This is
       the gate that matches the stated correctness property; see `UniverseSpec` on
       why the span gate alone does not (it admits stations dark for longer than a
       whole val window).
    4. At least one `station_class` row inside the span, and the Sticky share of
       those rows <= `max_sticky_fraction`.

    Gate 4's "at least one row" half is a real exclusion, not a formality: a station
    the classifier never saw cannot be shown to be non-Sticky, and admitting it on
    the grounds that no evidence exists would put exactly the unmeasurable stations
    into a population whose whole purpose is to be measurable. On batch1's frozen DB
    this costs ~35 of 751 stations.

    `restrict_to` narrows the scan to those station codes. Pure optimisation — the
    result is exactly the eligible subset of that list — for callers describing a
    known population instead of building a pool from the whole network.
    """
    council_ph, council_vals = _placeholders(spec.resolved_councils)
    start_int, end_int = date_to_int(spec.start_date), date_to_int(spec.end_date)
    min_days = _min_days(spec.min_coverage, spec.span_days)

    restrict_clause, restrict_vals = "", []
    if restrict_to is not None:
        if not restrict_to:
            return []
        restrict_ph, restrict_vals = _placeholders([int(c) for c in restrict_to])
        restrict_clause = f" AND dp.station_code IN ({restrict_ph})"

    coverage_rows = conn.execute(
        f"""SELECT s.station_code, s.council, s.brand, COUNT(DISTINCT dp.price_date)
              FROM daily_prices dp
              JOIN stations s ON s.station_code = dp.station_code
              JOIN fuel_types f ON f.id = dp.fuel_type_id
             WHERE f.code = ?
               AND dp.price_date BETWEEN ? AND ?
               AND s.council IN ({council_ph}){restrict_clause}
             GROUP BY s.station_code
            HAVING COUNT(DISTINCT dp.price_date) >= ?""",
        [ARBITER_FUEL_CODE, start_int, end_int, *council_vals, *restrict_vals, min_days],
    ).fetchall()
    if not coverage_rows:
        return []

    codes = [int(r[0]) for r in coverage_rows]
    code_ph, code_vals = _placeholders(codes)
    sticky_by_code: dict[int, float] = {
        int(code): sticky
        for code, sticky in conn.execute(
            f"""SELECT station_code,
                       AVG(CASE WHEN class = 'Sticky' THEN 1.0 ELSE 0.0 END)
                  FROM station_class
                 WHERE snapshot_date BETWEEN ? AND ?
                   AND station_code IN ({code_ph})
                 GROUP BY station_code""",
            [start_int, end_int, *code_vals],
        )
    }
    per_window = _window_coverage(conn, spec, codes)

    out: list[EligibleStation] = []
    for code, council, brand, n_days in coverage_rows:
        code = int(code)
        sticky = sticky_by_code.get(code)
        if sticky is None or sticky > spec.max_sticky_fraction:
            continue
        windows = per_window.get(code, [])
        if spec.windows and _fails_any_window(spec, windows):
            continue
        out.append(
            EligibleStation(
                station_code=code,
                council=council,
                brand=brand,
                coverage=n_days / spec.span_days,
                sticky_fraction=float(sticky),
                worst_window_coverage=_worst_window_coverage(windows),
            )
        )
    # Sorted by station_code as a documented postcondition. `draw_universe` does
    # NOT rely on it (it re-sorts its own input) — this is here so a caller reading
    # or persisting the eligible pool gets a stable, diffable order.
    out.sort(key=lambda s: s.station_code)
    return out


def station_pool_digest(pool: Sequence[EligibleStation]) -> str:
    """`count:hash` over an already-computed eligible pool — the pure half of
    `eligible_pool_digest`, split out (fps-916 review) so a caller that already has
    the pool (e.g. to also `draw_universe` from it) doesn't pay for a second
    `eligible_stations` DB scan just to digest it.

    NOT sensitive to how many of the pool were actually DRAWN — this hashes the
    pool `spec`'s gates admitted, not a sample of it (see `eligible_pool_digest`).
    """
    payload = ";".join(f"{s.station_code}:{s.coverage:.6f}" for s in pool)
    return f"{len(pool)}:{hashlib.sha256(payload.encode()).hexdigest()[:12]}"


def eligible_pool_digest(conn: sqlite3.Connection, spec: UniverseSpec) -> str:
    """A short hash of the pool `spec` admits — the DB-vintage half of a run's stamp.

    `UniverseSpec` records the knobs; this records what those knobs actually selected
    out of THIS database. `daily_prices` is rebuilt by `fill.py`, so a spec alone does
    not pin a universe (see `UniverseSpec`'s docstring). Stamp both, and two runs that
    drew different pools cannot look identical in meta.json.

    NOT sensitive to `spec.n` or `spec.seed` (fps-916 review finding) — `eligible_stations`
    never reads either; they only steer `draw_universe`'s SAMPLE of this pool. Two draws of
    different widths from an unchanged pool stamp the IDENTICAL digest here. This makes the
    function a DB-vintage provenance signal for the pool a spec's GATES admit, never an
    identity for a specific drawn `station_codes` list — `station_codes_digest` on the
    actual drawn codes is the right tool for that, and is what grading now compares on.
    """
    return station_pool_digest(eligible_stations(conn, spec))


def station_codes_digest(station_codes: Sequence[int]) -> str:
    """`count:hash` identity for an explicit, already-resolved station list — the same
    shape `eligible_pool_digest` produces, but a pure function of the codes themselves,
    no DB access (fps-916).

    `eligible_pool_digest` exists because a `UniverseSpec`'s PARAMETERS (n, seed, gates)
    do not pin which codes a re-run against a moved `daily_prices` would draw — the
    digest has to read the live DB to know what the spec actually selected. A list that
    was never drawn from a spec's pool has no such ambiguity: `fuel_signal.config
    .PREFERRED_STATIONS` (or any other caller-supplied `station_codes` override) is a
    fixed, versioned list of codes, not a query result that can drift under `fill.py`
    rebuilding `daily_prices` — the codes themselves are the whole identity, so hashing
    them directly is exact rather than an approximation of `eligible_pool_digest`'s job.
    """
    codes = sorted(int(c) for c in station_codes)
    payload = ",".join(str(c) for c in codes)
    return f"{len(codes)}:{hashlib.sha256(payload.encode()).hexdigest()[:12]}"


def allocate_by_stratum(sizes: Mapping[str, int], n: int) -> dict[str, int]:
    """Split `n` across strata proportionally to `sizes` (largest remainder).

    Returns a dict over every key of `sizes` (zeros included) summing to exactly
    `n`, with no stratum allocated more than it holds.

    Ties on the fractional remainder break on stratum NAME, ascending — arbitrary,
    but arbitrary-and-fixed is the requirement: a tie broken by dict order would
    make the whole universe depend on the order rows came back from SQLite.

    No cap-and-redistribute pass is needed, and one written "defensively" would be
    unreachable: with ``n <= total``, every quota satisfies ``n*c_k/total <= c_k``,
    so ``floor(quota_k) <= c_k``; the largest-remainder pass can push a stratum to
    ``c_k + 1`` only when ``floor(quota_k) == c_k``, which needs ``n >= total``, and
    at ``n == total`` the floors already sum to ``n`` so no remainder is handed out
    at all. The final ``max(alloc) <= sizes`` check below is therefore a live
    assertion about that argument, not a fallback that silently repairs a bad
    allocation — if it ever fires, the reasoning is wrong and the caller should see
    it rather than receive a quietly reshaped universe. `TestAllocateByStratum
    .test_never_allocates_more_than_a_stratum_holds` sweeps the argument's whole
    domain.
    """
    if n < 0:
        raise ValueError(f"allocate_by_stratum(): n must be >= 0; got {n}.")
    negative = {k: v for k, v in sizes.items() if v < 0}
    if negative:
        # A negative size is not a stratum that "holds nothing" — it silently
        # shrinks `total`, inflating every other stratum's quota past what it
        # actually holds, which is exactly the over-allocation the docstring
        # argues cannot happen. Reject it rather than let it falsify the proof.
        raise ValueError(
            f"allocate_by_stratum(): stratum sizes must be >= 0; got {negative!r}."
        )
    total = sum(sizes.values())
    if n > total:
        raise ValueError(
            f"allocate_by_stratum(): asked for {n} from strata holding {total}."
        )
    if total == 0:
        return {k: 0 for k in sizes}

    quotas = {k: n * v / total for k, v in sizes.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    remainder = n - sum(alloc.values())
    by_remainder = sorted(sizes, key=lambda k: (-(quotas[k] - alloc[k]), k))
    for k in by_remainder[:remainder]:
        alloc[k] += 1

    over = {k: alloc[k] for k in sizes if alloc[k] > sizes[k]}
    if over:  # pragma: no cover — unreachable; see the docstring's argument.
        raise AssertionError(
            f"allocate_by_stratum({sizes!r}, {n}) over-allocated {over!r}; the "
            "largest-remainder bound in this function's docstring is wrong."
        )
    return alloc


def sample_station_universe(conn: sqlite3.Connection, spec: UniverseSpec) -> list[int]:
    """Return `spec.n` station codes, sorted ascending.

    Stratified by **council**, proportional to each council's eligible-station count.
    Council is the stratification axis, rather than brand or price level, because:

    * The cycle propagates geographically — `lga_leadership` / `lga_phase_std` /
      `days_since_trough_entry_<lga>` are a whole feature family built on LGAs
      leading and lagging each other, so LGA is the axis along which two stations
      are most likely to make DIFFERENT decisions on the same day. Balancing it is
      what buys independent decisions rather than more copies of the same one.
    * It is the axis on which the reference population is most obviously narrow:
      the five preferred stations sit in just two councils (Blue Mountains,
      Penrith), both on the network's lagging edge (`project_lga_leadership`).
      An LGA-balanced sample is the population the homogeneity question is about.
    * Brand is largely nested inside geography and already enters the model as a
      feature; price LEVEL is downstream of both, and stratifying on something so
      close to the measured outcome (CPL) risks conditioning the estimate rather
      than describing the population.

    Raises `UniverseTooSmall` when the gates admit fewer than `spec.n` stations, and
    `ValueError` when `spec.windows` is None — see below.

    **This function requires `spec.windows`.** `describe_universe` does not, because it
    legitimately characterises populations that are never replayed; but a DRAWN universe
    has exactly one consumer, a `station_codes` list handed to
    `run_paired_realised_backtest`, so there is no honest span-only use of the draw. The
    asymmetry is the point: rather than make the unsafe mode merely non-default, it is
    unreachable from the path that feeds a replay (PR #361 review, question 2 — the
    reviewer's call, and the right one; `windows` has no sensible default value, since it
    depends on fold geometry this module cannot know, so "flip the default" was never
    actually available). A caller who genuinely wants a span-only sample says so in one
    line: `windows=((spec.start_date, spec.end_date),)`.
    """
    if spec.windows is None:
        raise ValueError(
            "sample_station_universe() requires spec.windows — the val window of every "
            "fold the universe will be replayed through. A span-level coverage gate "
            "cannot see a station that is dark for a whole window (on batch1 that is 189 "
            "of 599 stations, and station 414 is entirely dark for two consecutive "
            "folds), and aggregate_backtest skips such a cell silently. To sample without "
            "a replay in mind, say so explicitly: "
            "windows=((spec.start_date, spec.end_date),)."
        )
    eligible = eligible_stations(conn, spec)
    if len(eligible) < spec.n:
        raise UniverseTooSmall(
            f"{spec.n} stations requested but only {len(eligible)} pass the gates "
            f"(coverage >= {spec.min_coverage}, sticky <= {spec.max_sticky_fraction}, "
            f"{len(spec.resolved_councils)} councils, {spec.start_date}..{spec.end_date})."
        )
    return draw_universe(eligible, n=spec.n, seed=spec.seed)


def draw_universe(
    eligible: Sequence[EligibleStation], *, n: int, seed: int
) -> list[int]:
    """The pure half of `sample_station_universe`: stratify, allocate, draw.

    Separate from the DB query so the draw's determinism is testable without a
    fixture, and so the ordering guarantee below is a property of THIS function
    rather than of whatever plan SQLite happened to pick for the query upstream.

    `eligible` is canonicalised (sorted by station_code) before the shuffle, so
    the result is a function of the SET of eligible stations and nothing else —
    callers do not have to supply an order, and an unordered one cannot leak in.
    Raises `UniverseTooSmall` if `eligible` holds fewer than `n` stations.
    """
    pool = sorted(eligible, key=lambda s: s.station_code)
    if len(pool) < n:
        raise UniverseTooSmall(
            f"{n} stations requested but only {len(pool)} pass the gates."
        )
    if len({s.station_code for s in pool}) != len(pool):
        # A duplicated code would be drawn twice and quietly shrink the universe.
        raise ValueError("draw_universe(): eligible contains duplicate station codes.")

    sizes: dict[str, int] = {}
    for station in pool:
        sizes[station.council] = sizes.get(station.council, 0) + 1
    quota = allocate_by_stratum(sizes, n)

    # One RNG over the whole canonical pool, then fill each council's quota in that
    # single shuffled order. Deliberately NOT a per-council RNG seeded from the
    # council name: seeding on `hash(str)` varies with PYTHONHASHSEED between
    # processes, which would make the "reproducible" universe reproducible only
    # within one interpreter.
    random.Random(seed).shuffle(pool)

    remaining = dict(quota)
    picked: list[int] = []
    for station in pool:
        if remaining.get(station.council, 0) > 0:
            picked.append(station.station_code)
            remaining[station.council] -= 1
    return sorted(picked)


def describe_universe(
    conn: sqlite3.Connection,
    station_codes: Sequence[int],
    spec: UniverseSpec,
) -> dict:
    """A JSON-safe description of an ACTUAL station list, for a run's meta.json.

    Takes the list rather than re-sampling, so it can describe the five preferred
    stations on exactly the same axes as a sampled universe — which is the whole
    point: the homogeneity read in fps-nas is only interpretable if both populations
    are characterised the same way. Stations absent from `stations` are reported under
    `unknown_station_codes` rather than dropped silently.

    Stamps `spec.gates_dict()`, not `spec.as_dict()`: this function characterises a
    supplied list, which may be a population no draw produced, so recording `n`/`seed`
    here would stamp a draw that never happened. The caller that actually drew a
    universe stamps the full spec itself.

    The gates are REPORTED here, never enforced — the five preferred stations are an
    exogenous population and station 414 fails `min_coverage`. Dropping it would
    rewrite the very population being reported on. Failures are named per station
    (`gate_failures`) so a coverage problem cannot be confused with a station that
    merely sits outside a narrowed `councils` list.

    Both council fields count the same way and can disagree only in what they are
    counting: `stations_per_council` buckets a missing council under the literal key
    `"unknown"` so the counts always sum to `n_stations`, while `n_councils` counts
    real councils and excludes it. `n_unknown_council` is emitted so the two can be
    reconciled without inferring the rule.

    `worst_window_label_fraction` is the feature-row-availability figure `daily_prices`
    coverage cannot stand in for (#387, see the module docstring): `worst_window_coverage`
    can read 0.96 on a station-window with zero rows a WFCV screen would ever see. Same
    None-on-span-only convention as `worst_window_coverage`, and never a gate input.
    """
    codes = [int(c) for c in station_codes]
    duplicates = sorted({c for c in codes if codes.count(c) > 1})
    if duplicates:
        # Silently de-duplicating would make `n_stations` and every per-council
        # count describe a DIFFERENT population from the one the caller is about
        # to replay — and `aggregate_backtest` really would replay a repeated
        # station twice, double-weighting its litres in the pooled CPL.
        raise ValueError(
            f"describe_universe(): station_codes contains duplicates {duplicates}; "
            "a repeated station is double-weighted by aggregate_backtest, so this "
            "is a caller bug, not something to normalise away."
        )
    codes = sorted(codes)
    # restrict_to keeps this to the supplied stations instead of rebuilding the whole
    # network's pool for two summary fields (PR #361 review finding 6).
    eligible = {s.station_code: s for s in eligible_stations(conn, spec, restrict_to=codes)}
    failures = gate_failures(conn, spec, codes)

    code_ph, code_vals = _placeholders(codes)
    start_int, end_int = date_to_int(spec.start_date), date_to_int(spec.end_date)
    meta = {
        int(code): (council, brand)
        for code, council, brand in conn.execute(
            f"SELECT station_code, council, brand FROM stations WHERE station_code IN ({code_ph})",
            code_vals,
        )
    }
    coverage = {
        int(code): n / spec.span_days
        for code, n in conn.execute(
            f"""SELECT dp.station_code, COUNT(DISTINCT dp.price_date)
                  FROM daily_prices dp
                  JOIN fuel_types f ON f.id = dp.fuel_type_id
                 WHERE f.code = ? AND dp.price_date BETWEEN ? AND ?
                   AND dp.station_code IN ({code_ph})
                 GROUP BY dp.station_code""",
            [ARBITER_FUEL_CODE, start_int, end_int, *code_vals],
        )
    }
    # `prices` is the RAW observation table; `daily_prices` is it plus fill.py's
    # forward-filled gaps. The ratio is the share of replayed days on which the
    # station actually reported — the staleness axis `coverage` cannot see. Counted
    # and reported, never filtered on (see the module docstring).
    observed = {
        int(code): n
        for code, n in conn.execute(
            f"""SELECT p.station_code, COUNT(DISTINCT p.price_date)
                  FROM prices p
                  JOIN fuel_types f ON f.id = p.fuel_type_id
                 WHERE f.code = ? AND p.price_date BETWEEN ? AND ?
                   AND p.station_code IN ({code_ph})
                 GROUP BY p.station_code""",
            [ARBITER_FUEL_CODE, start_int, end_int, *code_vals],
        )
    }
    per_window = _window_coverage(conn, spec, codes)
    per_window_labels = _window_label_rows(conn, spec, codes)

    councils: dict[str, int] = {}
    brands: dict[str, int] = {}
    for code in codes:
        council, brand = meta.get(code, (None, None))
        councils[council or "unknown"] = councils.get(council or "unknown", 0) + 1
        brands[brand or "unknown"] = brands.get(brand or "unknown", 0) + 1

    coverages = [coverage.get(code, 0.0) for code in codes]
    worst_window = [
        w for c in codes if (w := _worst_window_coverage(per_window.get(c, []))) is not None
    ]
    worst_window_label = [
        w
        for c in codes
        if (w := _worst_window_label_fraction(per_window_labels.get(c, []))) is not None
    ]
    # Denominator is the station's own replayed days, not the span: a station that is
    # dark for part of the span is not thereby "stale" on the days it does not appear.
    observed_fractions = [
        observed.get(code, 0) / days
        for code in codes
        if (days := round(coverage.get(code, 0.0) * spec.span_days))
    ]
    return {
        "spec_gates": spec.gates_dict(),
        "n_stations": len(codes),
        "station_codes": codes,
        "unknown_station_codes": [c for c in codes if c not in meta],
        "n_councils": len({meta.get(c, (None, None))[0] for c in codes} - {None}),
        "n_unknown_council": sum(1 for c in codes if meta.get(c, (None, None))[0] is None),
        "stations_per_council": dict(sorted(councils.items())),
        "stations_per_brand": dict(sorted(brands.items())),
        "coverage_min": min(coverages) if coverages else None,
        "coverage_mean": sum(coverages) / len(coverages) if coverages else None,
        # The span figure's blind spot, made visible: None when the spec gates on the
        # span only, in which case nothing here can rule out a dark val window.
        "worst_window_coverage": min(worst_window) if worst_window else None,
        # The feature-row-availability axis `daily_prices` coverage cannot see (#387):
        # None when the spec gates on the span only. A subset-of-zero upper bound on
        # true `assemble_feature_rows` rows, never a gate input — see the module
        # docstring and `_window_label_rows`.
        "worst_window_label_fraction": min(worst_window_label) if worst_window_label else None,
        # Staleness, the axis `coverage` is blind to. ~2/3 of replayed days are
        # forward-filled for EVERY population, so a low number here is normal and is
        # not a defect in the station — it is there so a homogeneity read can compare
        # two populations on it instead of assuming they match.
        "observed_fraction_min": min(observed_fractions) if observed_fractions else None,
        "observed_fraction_median": (
            statistics.median(observed_fractions) if observed_fractions else None
        ),
        "n_eligible_of_supplied": len(eligible),
        "n_failing_spec_gates": len(failures),
        "gate_failures": {str(c): failures[c] for c in sorted(failures)},
    }


#: Seed every `--n-stations` draw in this repo uses. Not load-bearing to match — the
#: grading identity is `station_codes_digest` over the ACTUAL drawn codes, not the seed —
#: but keeping one value means `noise_floor --n-stations N` and `runner --n-stations N`
#: draw the IDENTICAL universe, so a floor and the runs it grades share a population by
#: construction instead of by a reviewer noticing. Same value
#: `experiments/2026-09-05_arbiter_universe_width/{timing,homogeneity}.py` drew with, so a
#: CLI run reproduces the population those scripts already measured rather than an
#: unvetted fresh sample of the same width.
UNIVERSE_SEED = 20260905


def draw_batch_universe(
    db_path, *, n: int, windows: Sequence[tuple[str, str]], seed: int = UNIVERSE_SEED
) -> tuple[list[int], dict, str]:
    """Draw a `n`-station population from a frozen batch DB, with its provenance.

    Returns `(station_codes, spec_dict, pool_digest)` — exactly the three things a
    caller stamps into its artifact. Shared by `noise_floor.py` (the ruler) and
    `runner.py` (the runs it grades) so that, **given the same `n`, `seed` and
    `windows`**, the two cannot draw different populations: a floor and a run whose
    populations disagree are refused by `dossier_tables._bank_admissibility`, and the
    cheapest way to never hit that refusal by accident is for both sides to call one
    function at one seed.

    **That guarantee is conditional on `windows`, and the callers do NOT always agree.**
    `noise_floor.py` plans with `_plan_folds(frame, {}, None)` — it has no outer-geometry
    options — while `runner.py` plans with the run's own `outer_fold_params`. So
    `runner --n-stations N --outer-val-days 60` draws from a pool gated on different
    windows than the floor used and may legitimately produce a different
    `station_population`. That is the SAFE direction: the mismatch is refused at grading
    rather than silently graded, and gating a run's universe on windows it does not
    replay would instead re-open the dark-fold hole `UniverseSpec`'s docstring exists to
    close (189/599 on batch1). Do NOT "fix" it by hardcoding `{}` here.

    Note `baseline_fingerprint` is columns-only (`fuel_signal/features.py`), so outer
    geometry is not otherwise part of a run's grading identity — this parameter makes
    `station_population` a partial proxy guard for a mismatch nothing checked before.

    `windows` is `(val_start, val_end)` DATE STRINGS (`_FoldPlan.val_start` is a
    `strftime("%Y-%m-%d")`), matching `UniverseSpec.windows`. Beware: `_fails_any_window`
    and `_worst_window_coverage` in this same module take a parameter also called
    `windows` that is `Sequence[tuple[int, int]]` of `(observed_count, window_days)`.
    Same name, unrelated meaning — do not write to the wrong one by analogy.

    `windows` is passed in rather than derived here on purpose. Deriving it needs
    `_plan_folds` and `load_features`, and importing those would turn this module from a
    leaf (stdlib + `fuel_signal` only) into one that pulls in the whole realised-arbiter
    stack — and `noise_floor.py` already imports `runner.py`, so a shared helper that
    reached upward would have to thread a cycle. Callers do the two-line derivation:

        frame = load_features(batch_dir / "features.csv")
        windows = tuple((p.val_start, p.val_end) for p in _plan_folds(frame, {}, None))

    Use the REAL val windows, never the span envelope: a span-level gate admits a station
    that is dark for one whole fold (`UniverseSpec`'s docstring — 189/599 on batch1) and
    `aggregate_backtest` then skips that cell silently.

    The returned digest is `station_pool_digest(eligible)` — the ELIGIBLE POOL the spec's
    gates admit, which does NOT vary with `n` and so cannot serve as the grading identity
    (that is `station_codes_digest` over the returned codes, which the caller stamps as
    `station_population`). It answers a different question: did the pool this was drawn
    from move under `fill.py` rebuilding `daily_prices`. See
    `feedback_identity_digest_vs_provenance_digest` for why conflating the two is a trap.
    """
    windows = tuple(windows)
    if not windows:
        # Reachable, not theoretical: `_plan_folds` returns () when the fold geometry
        # admits no window (e.g. --outer-train-min-days 99999), and indexing below would
        # raise a bare IndexError pointing here — a WORSE diagnostic than the geometry
        # error the same flags produce WITHOUT --n-stations. Fail with the actual cause.
        raise ValueError(
            f"draw_batch_universe(): no fold windows to gate a {n}-station universe on. "
            "The outer fold geometry produced zero validation windows — fix that first; "
            "the universe draw is downstream of it."
        )
    spec = UniverseSpec(
        n=n, seed=seed,
        start_date=windows[0][0], end_date=windows[-1][1], windows=windows,
    )
    conn = sqlite3.connect(db_path)
    try:
        # Called ONCE and reused for both the draw and the pool digest (review of
        # PR #362): `sample_station_universe` + a separate `eligible_pool_digest` each
        # ran their own full gated-pool + per-window coverage scan over the same conn.
        eligible = eligible_stations(conn, spec)
        station_codes = draw_universe(eligible, n=n, seed=seed)
        pool_digest = station_pool_digest(eligible)
    finally:
        conn.close()
    return station_codes, spec.as_dict(), pool_digest

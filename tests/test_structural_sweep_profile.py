"""Keep the local structural sweep profile aligned with its routine and gate."""

import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "docs/routines/structural-sweep.toml"
ROUTINE = ROOT / "docs/routines/structural-sweep.md"
EXPECTED_REPO = "edwinsteele/fuel-price-signal"


def validate_profile(profile: str, routine: str, root: Path) -> None:
    # Oikonomos structural_sweep_gate.py _configuration at
    # e145d9d85007de1597ad2b7334822868907c7cd5 accepts
    # repo, tracker, optional source_root and exclude_paths. This profile uses
    # the three-key row of #464's table: no exclusions are needed here.
    data = tomllib.loads(profile)
    if set(data) != {"repo", "tracker", "source_root"}:
        raise ValueError("unexpected profile keys")
    if data["repo"] != EXPECTED_REPO:
        raise ValueError("wrong repository")
    tracker = data["tracker"]
    if type(tracker) is not int or tracker <= 0:
        raise ValueError("tracker must be a positive issue number")
    source = data["source_root"]
    if not isinstance(source, str) or not source or Path(source).is_absolute():
        raise ValueError("invalid source root")
    if any(part in (".", "..") for part in source.split("/")):
        raise ValueError("invalid source root")
    candidate = root / source
    if not candidate.is_dir() or not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError("source root missing or outside checkout")
    if source != "fuel_signal":
        raise ValueError("wrong source root")

    section = routine.partition("## Source roots\n")[2].partition("\n## ")[0]
    first_root = re.search(r"`([^`]+)`", section)
    if first_root is None or first_root[1].rstrip("/") != source:
        raise ValueError("routine source root mismatch")
    link = f"https://github.com/{EXPECTED_REPO}/issues/{tracker}"
    if not re.search(rf"\[[^]]*#{tracker}\]\({re.escape(link)}\)", routine):
        raise ValueError("routine tracker link mismatch")


def test_checked_in_profile() -> None:
    validate_profile(PROFILE.read_text(), ROUTINE.read_text(), ROOT)


@pytest.mark.parametrize(
    "old,new",
    [
        ('tracker = 466\n', ""),
        ('tracker = 466', 'tracker = 0'),
        ('tracker = 466', 'tracker = -1'),
        ('tracker = 466', 'tracker = true'),
        ('tracker = 466', 'tracker = "464"'),
        ('repo = "edwinsteele/fuel-price-signal"\n', ""),
        ('repo = "edwinsteele/fuel-price-signal"', 'repo = "other/repo"'),
        ('source_root = "fuel_signal"', 'source_root = ""'),
        ('source_root = "fuel_signal"', 'source_root = "/fuel_signal"'),
        ('source_root = "fuel_signal"', 'source_root = "../fuel_signal"'),
        ('source_root = "fuel_signal"', 'source_root = "missing"'),
        ('source_root = "fuel_signal"', 'source_root = "fuel_signal"\nsources = "x"'),
        ('source_root = "fuel_signal"', 'source_root = "fuel_signal"\nexclude_paths = []'),
        ('tracker = 466', 'tracker = '),
    ],
)
def test_rejects_malformed_profile(old: str, new: str) -> None:
    with pytest.raises((ValueError, tomllib.TOMLDecodeError)):
        validate_profile(PROFILE.read_text().replace(old, new), ROUTINE.read_text(), ROOT)


@pytest.mark.parametrize(
    "old,new",
    [
        ("`fuel_signal`", "`tests`"),
        ("## Source roots\n", "## Other roots\n"),
        ("issues/466", "issues/464"),
    ],
)
def test_rejects_malformed_routine(old: str, new: str) -> None:
    with pytest.raises(ValueError):
        validate_profile(PROFILE.read_text(), ROUTINE.read_text().replace(old, new), ROOT)


def test_accepts_trailing_slash_in_routine_root() -> None:
    validate_profile(
        PROFILE.read_text(), ROUTINE.read_text().replace("`fuel_signal`", "`fuel_signal/`"), ROOT
    )

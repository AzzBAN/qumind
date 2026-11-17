"""Absolute quality floors and ceilings from a committed thresholds file."""

import json
from pathlib import Path

import pytest

from evals.errors import EvalError
from evals.schema import Measurement
from evals.thresholds import check_thresholds, default_thresholds_path, load_thresholds


def _m(metric: str, value: float, **labels: str) -> Measurement:
    return Measurement(metric=metric, labels=labels, value=value)


def _file(tmp_path: Path, thresholds: list[dict[str, object]]) -> Path:
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"thresholds": thresholds}), encoding="utf-8")
    return path


def test_measurement_below_min_breaches(tmp_path: Path) -> None:
    thresholds = load_thresholds(_file(tmp_path, [{"metric": "targeted.recall", "min": 0.8}]))

    breaches = check_thresholds(thresholds, [_m("targeted.recall", 0.7, language="id")])

    assert [b.key for b in breaches] == ["targeted.recall{language=id}"]
    assert "min 0.8" in breaches[0].reason


def test_measurement_above_max_breaches(tmp_path: Path) -> None:
    thresholds = load_thresholds(_file(tmp_path, [{"metric": "x.rate", "max": 0.0}]))

    assert check_thresholds(thresholds, [_m("x.rate", 0.1)])
    assert not check_thresholds(thresholds, [_m("x.rate", 0.0)])


def test_labels_restrict_which_measurements_a_threshold_applies_to(tmp_path: Path) -> None:
    thresholds = load_thresholds(
        _file(tmp_path, [{"metric": "c.evenness", "labels": {"strategy": "coverage"}, "min": 0.4}])
    )
    measurements = [
        _m("c.evenness", 0.0, strategy="path_order_reference"),
        _m("c.evenness", 0.5, strategy="coverage"),
    ]

    assert check_thresholds(thresholds, measurements) == []


def test_threshold_matching_no_measurement_is_a_breach(tmp_path: Path) -> None:
    thresholds = load_thresholds(_file(tmp_path, [{"metric": "gone.metric", "min": 0.5}]))

    (breach,) = check_thresholds(thresholds, [_m("other.metric", 1.0)])

    assert "no measurement" in breach.reason


def test_threshold_without_bounds_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="min or max"):
        load_thresholds(_file(tmp_path, [{"metric": "x.rate"}]))


def test_missing_thresholds_file_means_no_thresholds(tmp_path: Path) -> None:
    assert load_thresholds(tmp_path / "absent.json") == ()


def test_committed_smoke_thresholds_load() -> None:
    thresholds = load_thresholds(default_thresholds_path("smoke", "fake"))

    assert {t.metric for t in thresholds} >= {"targeted.recall", "coverage.series_group_recall"}


def test_local_models_read_their_own_thresholds_file() -> None:
    assert default_thresholds_path("smoke", "local").name == "smoke.local.json"

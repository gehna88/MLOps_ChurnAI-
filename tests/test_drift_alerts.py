"""Drift alerts: the warning band, the alerter's rules, the study markers and GET /drift/alerts."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from churnai.api.app import create_app
from churnai.config import Settings, load_settings
from churnai.data.schema import FEATURE_COLUMNS
from churnai.exceptions import ConfigError
from churnai.models.bundle import ModelBundle
from churnai.monitoring import drift_study as core
from churnai.monitoring.alerts import (
    EVENT_ALERT,
    EVENT_RESOLVED,
    LEVEL_DRIFT,
    LEVEL_OK,
    LEVEL_WARNING,
    DriftAlerter,
    worst_level,
)
from churnai.monitoring.drift import DriftMonitor, DriftReport, ReferenceProfile
from tests.conftest import CONFIG_FILE

WARNING, ALERT = 0.1, 0.2
COOLDOWN = 60


def report(status: str, psi: dict[str, float] | None = None) -> DriftReport:
    psi = psi or {}
    return DriftReport(
        status=status,
        window_size=200,
        feature_psi=psi,
        drifted_features=sorted(f for f, v in psi.items() if v > ALERT),
        warning_features=sorted(f for f, v in psi.items() if WARNING < v <= ALERT),
        prediction_psi=0.01,
    )


OK = report(DriftMonitor.STATUS_OK, {"Age": 0.02})
WARN = report(DriftMonitor.STATUS_WARNING, {"Age": 0.15})
DRIFT = report(DriftMonitor.STATUS_DRIFT, {"Age": 0.35, "Balance": 0.12})
TOO_FEW = DriftReport(status=DriftMonitor.STATUS_INSUFFICIENT, window_size=3)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def alerter(clock: Clock) -> DriftAlerter:
    return DriftAlerter("A", cooldown_seconds=COOLDOWN, history_size=10, clock=clock)


# ------------------------------------------------------------ warning band ---
@pytest.fixture
def features(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    return sample_raw_df[list(FEATURE_COLUMNS)].reset_index(drop=True)


def test_monitor_reports_a_warning_between_the_thresholds(features: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    reference = ReferenceProfile.fit(features, rng.uniform(size=len(features)), bins=10)
    monitor = DriftMonitor(reference, window_size=500, min_samples=50, alert_threshold=10.0,
                           warning_threshold=0.1)
    shifted = features.sample(400, random_state=2).assign(Age=lambda d: d["Age"] + 25)
    monitor.observe(shifted, rng.uniform(size=len(shifted)))
    result = monitor.report()
    assert result.status == DriftMonitor.STATUS_WARNING
    assert "Age" in result.warning_features and not result.drifted_features
    assert not result.drift_detected


def test_warning_threshold_must_be_below_the_alert_threshold(tmp_path) -> None:
    raw = yaml.safe_load(CONFIG_FILE.read_text())
    raw["monitoring"]["psi_warning_threshold"] = 0.3
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="psi_warning_threshold"):
        load_settings(config_path=bad, root=tmp_path)


# ----------------------------------------------------------------- alerter ---
def test_ok_traffic_raises_nothing(alerter: DriftAlerter) -> None:
    assert alerter.check(OK, "v1") is None
    assert alerter.check(TOO_FEW, "v1") is None
    assert alerter.history() == [] and alerter.level == LEVEL_OK


def test_alert_when_the_level_rises(alerter: DriftAlerter) -> None:
    warning = alerter.check(WARN, "v1")
    assert warning and warning.level == LEVEL_WARNING and warning.event == EVENT_ALERT
    assert warning.warning_features == {"Age": 0.15}
    drift = alerter.check(DRIFT, "v1")  # rising beats the cooldown
    assert drift and drift.level == LEVEL_DRIFT
    assert drift.drifted_features == {"Age": 0.35} and drift.warning_features == {"Balance": 0.12}
    assert "retrain" in drift.message
    assert [a["level"] for a in alerter.history()] == [LEVEL_DRIFT, LEVEL_WARNING]  # newest first


def test_repeats_only_after_the_cooldown(alerter: DriftAlerter, clock: Clock) -> None:
    assert alerter.check(DRIFT, "v1")
    clock.now = COOLDOWN - 1
    assert alerter.check(DRIFT, "v1") is None
    clock.now = COOLDOWN
    assert alerter.check(DRIFT, "v1")
    assert len(alerter.history()) == 2


def test_falling_back_to_ok_is_resolved_once(alerter: DriftAlerter) -> None:
    alerter.check(DRIFT, "v1")
    resolved = alerter.check(OK, "v1")
    assert resolved and resolved.event == EVENT_RESOLVED and resolved.level == LEVEL_OK
    assert alerter.check(OK, "v1") is None
    assert alerter.check(DRIFT, "v1")  # a new episode alerts straight away


def test_too_few_rows_keep_the_current_level(alerter: DriftAlerter) -> None:
    alerter.check(WARN, "v1")
    assert alerter.check(TOO_FEW, "v1") is None
    assert alerter.level == LEVEL_WARNING


def test_alerts_are_logged_as_warning_and_error(
    alerter: DriftAlerter, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="churnai.monitoring.alerts"):
        alerter.check(WARN, "v1")
        alerter.check(DRIFT, "v1")
    levels = [r.levelno for r in caplog.records]
    assert levels == [logging.WARNING, logging.ERROR]
    assert all(r.fields["event"] == EVENT_ALERT for r in caplog.records)
    assert [r.fields["alert_level"] for r in caplog.records] == [LEVEL_WARNING, LEVEL_DRIFT]
    assert all("level" not in r.fields for r in caplog.records)  # never overwrites the log level


def test_worst_level() -> None:
    assert worst_level([LEVEL_OK, LEVEL_DRIFT, LEVEL_WARNING]) == LEVEL_DRIFT
    assert worst_level([]) == LEVEL_OK


# ------------------------------------------------------------------- study ---
def test_study_alert_level() -> None:
    assert core.alert_level({"Age": 0.05}, WARNING, ALERT) == LEVEL_OK
    assert core.alert_level({"Age": 0.15}, WARNING, ALERT) == LEVEL_WARNING
    assert core.alert_level({"Age": 0.25, "Balance": 0.01}, WARNING, ALERT) == LEVEL_DRIFT


def test_study_alerts_fire_when_the_level_rises() -> None:
    def step(k: int, level: str, psi: dict[str, float]) -> dict:
        return {"step": k, "new_slice": k + 1, "alert_level": level,
                "drifted_features": sorted(f for f, v in psi.items() if v > ALERT),
                "psi_levels": {f: core.psi_level(v, WARNING, ALERT) for f, v in psi.items()}}

    steps = [step(1, LEVEL_OK, {"Age": 0.02}), step(2, LEVEL_WARNING, {"Age": 0.15}),
             step(3, LEVEL_WARNING, {"Age": 0.18}), step(4, LEVEL_DRIFT, {"Age": 0.3, "Balance": 0.12})]
    assert core.step_alerts(steps) == [
        {"step": 2, "new_slice": 3, "level": LEVEL_WARNING, "features": ["Age"]},
        {"step": 4, "new_slice": 5, "level": LEVEL_DRIFT, "features": ["Age"]},
    ]


# --------------------------------------------------------------------- API ---
@pytest.fixture
def client(trained_project: Settings, bundle: ModelBundle) -> Iterator[TestClient]:
    monitoring = trained_project.monitoring.model_copy(
        update={"drift_min_samples": 20, "alert_check_every": 10}
    )
    settings = trained_project.model_copy(update={"monitoring": monitoring})
    with TestClient(create_app(settings, bundle)) as test_client:
        yield test_client


@pytest.mark.slow
def test_alerts_endpoint_before_any_traffic(client: TestClient) -> None:
    body = client.get("/drift/alerts").json()
    assert body["level"] == LEVEL_OK and body["alerts"] == []
    assert body["variants"]["A"]["status"] == DriftMonitor.STATUS_INSUFFICIENT
    assert body["psi_warning_threshold"] < body["psi_alert_threshold"]


@pytest.mark.slow
def test_drifted_traffic_raises_a_drift_alert(client: TestClient, customer: dict) -> None:
    older = {**customer, "age": 85, "geography": "Germany", "balance": 250000.0}
    response = client.post("/predict/batch", json={"customers": [older] * 40})
    assert response.status_code == 200
    body = client.get("/drift/alerts").json()
    assert body["level"] == LEVEL_DRIFT
    latest = body["alerts"][0]
    assert latest["level"] == LEVEL_DRIFT and latest["variant"] == "A"
    assert "Age" in latest["drifted_features"]
    assert client.get("/stats").json()["drift"]["status"] == DriftMonitor.STATUS_DRIFT


@pytest.mark.slow
def test_alerts_endpoint_needs_a_model(tmp_path) -> None:
    settings = load_settings(config_path=CONFIG_FILE, root=tmp_path)
    with TestClient(create_app(settings)) as test_client:
        assert test_client.get("/drift/alerts").status_code == 503

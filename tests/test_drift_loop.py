"""Live A/B results, the promotion step and the drift -> retrain -> A/B -> promote loop."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from churnai.api.ab import CUSTOMER_ID_HEADER, VARIANT_A, VARIANT_B
from churnai.api.app import create_app
from churnai.config import Settings
from churnai.models.bundle import ModelBundle
from churnai.models.tracking import NullTracker
from churnai.monitoring.drift import DriftMonitor
from churnai.pipelines import ab_online, ab_promote, drift_loop, prepare_data, train


def ab_settings(settings: Settings, tmp_path: Path) -> Settings:
    ab = settings.ab_test.model_copy(update={
        "enabled": True, "bundle_dir": tmp_path / "ab",
        "predictions_log": tmp_path / "predictions.jsonl", "feedback_log": tmp_path / "feedback.jsonl",
    })
    return settings.model_copy(update={"ab_test": ab})


# ------------------------------------------------------------- evaluate ---
def outcomes(recall_a: float, recall_b: float, n: int = 8000, churn: float = 0.25) -> pd.DataFrame:
    """Customers split evenly; each arm catches ``recall`` of its churners."""
    rng = np.random.default_rng(0)
    rows = []
    for variant, recall in ((VARIANT_A, recall_a), (VARIANT_B, recall_b)):
        exited = rng.uniform(size=n) < churn
        caught = exited & (rng.uniform(size=n) < recall)
        false_alarm = ~exited & (rng.uniform(size=n) < 0.1)
        predicted = caught | false_alarm
        rows.append(pd.DataFrame({
            "model_variant": variant, "model_version": f"m{variant}", "exited": exited.astype(int),
            "churn_prediction": predicted, "churn_probability": np.where(predicted, 0.8, 0.2),
        }))
    return pd.concat(rows, ignore_index=True)


def test_evaluate_needs_outcomes_in_both_arms(project: Settings) -> None:
    assert ab_online.evaluate(pd.DataFrame(), 0.6, project)["verdict"] == ab_online.VERDICT_NO_DATA
    only_a = outcomes(0.6, 0.6).query("model_variant == 'A'")
    assert ab_online.evaluate(only_a, 0.6, project)["verdict"] == ab_online.VERDICT_NO_DATA


def test_evaluate_promotes_a_clear_winner_and_keeps_a_tie(project: Settings) -> None:
    win = ab_online.evaluate(outcomes(0.55, 0.75), 0.55, project)
    assert win["verdict"] == ab_online.VERDICT_PROMOTE and win["powered"]
    assert win["recall_diff"] > 0 and win["cost_diff"]["mean"] < 0
    tie = ab_online.evaluate(outcomes(0.6, 0.6), 0.6, project)
    assert tie["verdict"] == ab_online.VERDICT_KEEP
    small = ab_online.evaluate(outcomes(0.55, 0.75, n=200), 0.55, project)
    assert small["verdict"] == ab_online.VERDICT_UNDERPOWERED
    json.dumps(win)  # plain JSON for the API


# ----------------------------------------------------------- /ab/results ---
@pytest.fixture
def ab_client(trained_project: Settings, bundle: ModelBundle, tmp_path: Path) -> Iterator[TestClient]:
    challenger = replace(bundle, metadata=replace(bundle.metadata, model_name="challenger"))
    with TestClient(create_app(ab_settings(trained_project, tmp_path), bundle, challenger)) as client:
        yield client


@pytest.mark.slow
def test_ab_results_before_and_after_feedback(
    ab_client: TestClient, trained_project: Settings, sample_raw_df: pd.DataFrame
) -> None:
    assert ab_client.get("/ab/results").json()["verdict"] == ab_online.VERDICT_NO_DATA
    rows = sample_raw_df.sample(300, random_state=1)  # the sample is grouped by outcome
    for i, (payload, exited) in enumerate(zip(drift_loop._payloads(rows), rows["Exited"], strict=True)):
        ab_client.post("/predict", json=payload, headers={CUSTOMER_ID_HEADER: f"c{i}"}).raise_for_status()
        ab_client.post("/feedback", json={"customer_id": f"c{i}", "exited": int(exited)}).raise_for_status()
    body = ab_client.get("/ab/results").json()
    assert body["customers"] == 300 and body["a"]["customers"] + body["b"]["customers"] == 300
    assert body["variants"][VARIANT_B].startswith("challenger")
    assert body["verdict"] in {ab_online.VERDICT_UNDERPOWERED, ab_online.VERDICT_KEEP}


@pytest.mark.slow
def test_ab_results_without_a_test_is_404(trained_project: Settings, bundle: ModelBundle) -> None:
    with TestClient(create_app(trained_project, bundle)) as client:
        assert client.get("/ab/results").status_code == 404


@pytest.mark.slow
def test_ab_enabled_without_bundles_serves_the_champion(trained_project: Settings, tmp_path: Path) -> None:
    with TestClient(create_app(ab_settings(trained_project, tmp_path))) as client:
        assert client.get("/health").json()["model_loaded"] is True
        assert client.get("/stats").json()["ab_test"] is None


# ------------------------------------------------------------------- loop ---
@pytest.fixture(scope="module")
def loop_settings(trained_project: Settings) -> Settings:
    loop = trained_project.drift_loop.model_copy(update={"batch_size": 100})
    return trained_project.model_copy(update={"drift_loop": loop})


@pytest.fixture(scope="module")
def loop_results(loop_settings: Settings) -> dict:
    return drift_loop.run(loop_settings)


@pytest.mark.slow
def test_loop_monitors_until_a_drift_alert_then_retrains_and_ab_tests(loop_results: dict) -> None:
    batches = loop_results["batches"]
    alert = loop_results["alert_batch"]
    assert alert is not None, [b["level"] for b in batches]
    monitor = [b for b in batches if b["phase"] == drift_loop.PHASE_MONITOR]
    assert monitor[-1]["batch"] == alert and monitor[-1]["level"] == "drift"
    assert all(b["level"] != "drift" for b in monitor[:-1])  # stops at the first drift alert
    assert any(b["phase"] == drift_loop.PHASE_AB for b in batches)
    challenger = loop_results["models"]["challenger"]
    assert challenger["registered_version"] and challenger["version"].startswith("challenger")
    assert loop_results["verdict"] in {ab_online.VERDICT_PROMOTE, ab_online.VERDICT_KEEP,
                                       ab_online.VERDICT_UNDERPOWERED}
    assert loop_results["ab"]["a"]["customers"] + loop_results["ab"]["b"]["customers"] == (
        loop_results["traffic_rows"] - loop_results["alert_after_customers"])


@pytest.mark.slow
def test_loop_writes_its_report_and_uses_its_own_registry(
    loop_settings: Settings, loop_results: dict
) -> None:
    out = loop_settings.resolve(loop_settings.drift_loop.output_dir)
    for name in (drift_loop.RESULTS_FILE, drift_loop.REPORT_FILE, drift_loop.TIMELINE_PLOT,
                 drift_loop.CHAMPION_FILE):
        assert (out / name).is_file(), name
    assert not list(out.glob("*.jsonl"))
    assert "## 3. A/B test" in (out / drift_loop.REPORT_FILE).read_text()
    client = mlflow.MlflowClient(tracking_uri=loop_settings.mlflow_tracking_uri)
    name = loop_settings.drift_loop.registered_model_name
    aliases = {a: str(client.get_model_version_by_alias(name, a).version) for a in ("champion", "challenger")}
    expected = {"champion": "2", "challenger": "1"} if loop_results["promoted"] else {
        "champion": "1", "challenger": "2"}
    assert aliases == expected
    served = ModelBundle.load(out / drift_loop.CHAMPION_FILE).metadata.model_name
    assert served == ("challenger" if loop_results["promoted"] else "champion")


@pytest.mark.slow
def test_promote_swaps_aliases_only_when_b_wins(
    loop_settings: Settings, loop_results: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = ab_settings(loop_settings, tmp_path).model_copy(update={
        "paths": loop_settings.paths.model_copy(update={"model_dir": tmp_path / "models"}),
        "root": tmp_path,
    })
    tracker = drift_loop.make_loop_tracker(loop_settings)
    client = mlflow.MlflowClient(tracking_uri=loop_settings.mlflow_tracking_uri)
    name = loop_settings.drift_loop.registered_model_name
    champion_before = str(client.get_model_version_by_alias(name, "champion").version)

    monkeypatch.setattr(ab_promote, "results_from_logs", lambda s: {"verdict": ab_online.VERDICT_KEEP})
    kept = ab_promote.run(settings, tracker=tracker)
    assert not kept["promoted"]
    assert str(client.get_model_version_by_alias(name, "champion").version) == champion_before

    monkeypatch.setattr(ab_promote, "results_from_logs", lambda s: {"verdict": ab_online.VERDICT_PROMOTE})
    assert ab_promote.run(settings, tracker=tracker, dry_run=True)["promoted"] is False
    promoted = ab_promote.run(settings, tracker=tracker)
    assert promoted["promoted"] and promoted["registry"]["previous_champion_version"] == champion_before
    new_champion = str(client.get_model_version_by_alias(name, "champion").version)
    assert new_champion != champion_before
    assert ModelBundle.load(settings.model_path).metadata.registered_version == new_champion
    assert settings.ab_bundle_path(VARIANT_A).is_file() and settings.ab_bundle_path(VARIANT_B).is_file()
    decision = json.loads(settings.resolve(ab_promote.DECISION_FILE).read_text())
    assert decision["verdict"] == ab_online.VERDICT_PROMOTE and decision["promoted"]
    assert train.read_promoted_champion(settings) == "challenger"  # committed, so CI keeps it


@pytest.mark.slow
def test_training_keeps_a_promoted_champion(project: Settings) -> None:
    prepare_data.run(project)
    best = train.run(project, tracker=NullTracker())
    promoted = next(n for n in best.leaderboard["model"] if n != best.champion)
    path = project.resolve(project.training.promoted_champion_file)
    path.write_text(yaml.safe_dump({"champion": promoted}))
    outcome = train.run(project, tracker=NullTracker())
    assert outcome.champion == promoted and outcome.challenger == best.champion
    path.write_text(yaml.safe_dump({"champion": "not_a_candidate"}))
    assert train.run(project, tracker=NullTracker()).champion == best.champion


def test_drift_alerts_report_feature_psi(trained_project: Settings, bundle: ModelBundle) -> None:
    with TestClient(create_app(trained_project, bundle)) as client:
        variant = client.get("/drift/alerts").json()["variants"][VARIANT_A]
    assert variant["status"] == DriftMonitor.STATUS_INSUFFICIENT and variant["feature_psi"] == {}

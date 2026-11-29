"""API latency: per-route stats, model time, the response header, the latency log and its report."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from churnai.api.app import RESPONSE_TIME_HEADER, create_app
from churnai.config import Settings
from churnai.exceptions import ChurnAIError
from churnai.models.bundle import ModelBundle
from churnai.monitoring.metrics import RequestMetrics, latency_summary
from churnai.pipelines import latency_report


# ------------------------------------------------------------- unit level ---
def test_latency_summary() -> None:
    summary = latency_summary([10.0, 20.0, 30.0, 40.0])
    assert summary["count"] == 4 and summary["avg_ms"] == 25.0 and summary["max_ms"] == 40.0
    assert summary["p50_ms"] == 25.0
    assert latency_summary([]) == {"count": 0, "avg_ms": None, "p50_ms": None, "p95_ms": None,
                                   "p99_ms": None, "max_ms": None}


def test_latency_is_kept_per_route_with_model_time() -> None:
    metrics = RequestMetrics(latency_window=100)
    metrics.record("/health", 200, 1.0)
    metrics.record("/predict", 200, 50.0, model_ms=30.0)
    metrics.record("/predict", 200, 70.0, model_ms=40.0)
    snap = metrics.snapshot()
    assert snap["latency_by_route"]["/health"]["avg_ms"] == 1.0
    assert snap["latency_by_route"]["/predict"]["avg_ms"] == 60.0
    assert snap["model_latency_by_route"] == {"/predict": latency_summary([30.0, 40.0])}
    assert snap["latency"]["avg_ms"] == pytest.approx(40.33, abs=0.01)  # all routes together


def test_report_summarises_the_log(tmp_path) -> None:
    rows = [
        {"timestamp": "t1", "request_id": "a", "route": "/predict", "status": 200,
         "latency_ms": 40.0, "model_ms": 30.0},
        {"timestamp": "t2", "request_id": "b", "route": "/predict", "status": 422,
         "latency_ms": 2.0, "model_ms": None},
        {"timestamp": "t3", "request_id": "c", "route": "/health", "status": 200,
         "latency_ms": 1500.0, "model_ms": None},
    ]
    log = tmp_path / "latency.jsonl"
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n{not json\n")
    summary = latency_report.summarise(latency_report.read_log(log), slow_ms=1000)
    assert summary["requests"] == 3 and summary["slow_requests"] == 1
    predict = summary["routes"]["/predict"]
    assert predict["count"] == 2 and predict["errors"] == 1 and predict["model"]["avg_ms"] == 30.0
    assert summary["routes"]["/health"]["model"] is None
    assert summary["slowest"][0]["request_id"] == "c"
    md = latency_report.write_markdown(summary, tmp_path / "report.md").read_text()
    assert "| `/predict` | 2 | 1 |" in md


def test_report_needs_a_log(project: Settings) -> None:
    with pytest.raises(ChurnAIError, match="No latency log"):
        latency_report.run(project)


# -------------------------------------------------------------------- API ---
@pytest.fixture
def client(trained_project: Settings, bundle: ModelBundle, tmp_path) -> Iterator[TestClient]:
    monitoring = trained_project.monitoring.model_copy(
        update={"latency_log": tmp_path / "latency.jsonl", "slow_request_ms": 1000}
    )
    settings = trained_project.model_copy(update={"monitoring": monitoring})
    with TestClient(create_app(settings, bundle)) as test_client:
        test_client.latency_log = tmp_path / "latency.jsonl"  # type: ignore[attr-defined]
        yield test_client


@pytest.mark.slow
def test_responses_carry_their_latency(client: TestClient, customer: dict) -> None:
    response = client.post("/predict", json=customer)
    assert float(response.headers[RESPONSE_TIME_HEADER]) > 0


@pytest.mark.slow
def test_stats_report_latency_per_route_and_model_time(client: TestClient, customer: dict) -> None:
    client.get("/health")
    client.post("/predict", json=customer)
    client.post("/explain", json=customer)
    stats = client.get("/stats").json()
    assert {"/health", "/predict", "/explain"} <= set(stats["latency_by_route"])
    assert stats["latency_by_route"]["/predict"]["count"] == 1
    model = stats["model_latency_by_route"]
    assert set(model) == {"/predict", "/explain"}  # only routes that run the model
    assert 0 < model["/predict"]["avg_ms"] <= stats["latency_by_route"]["/predict"]["avg_ms"]


@pytest.mark.slow
def test_every_request_is_written_to_the_latency_log(client: TestClient, customer: dict) -> None:
    client.post("/predict", json=customer)
    client.post("/predict", json={**customer, "age": -1})  # 422: rejected before the model
    client.get("/robots933456.txt")  # Azure's startup probe is not logged
    rows = [json.loads(line) for line in client.latency_log.read_text().splitlines()]  # type: ignore[attr-defined]
    assert [(r["route"], r["status"]) for r in rows] == [("/predict", 200), ("/predict", 422)]
    assert rows[0]["model_ms"] > 0 and rows[1]["model_ms"] is None
    assert {"timestamp", "request_id", "method", "latency_ms", "variant"} <= set(rows[0])


@pytest.mark.slow
def test_slow_requests_are_logged_as_warnings(
    trained_project: Settings, bundle: ModelBundle, customer: dict, caplog: pytest.LogCaptureFixture
) -> None:
    monitoring = trained_project.monitoring.model_copy(
        update={"latency_log": None, "slow_request_ms": 0.001}
    )
    settings = trained_project.model_copy(update={"monitoring": monitoring})
    with TestClient(create_app(settings, bundle)) as test_client:
        logging.getLogger().addHandler(caplog.handler)  # create_app reconfigures the root logger
        try:
            test_client.post("/predict", json=customer)
        finally:
            logging.getLogger().removeHandler(caplog.handler)
    slow = [r for r in caplog.records if r.getMessage() == "slow_request"]
    assert slow and slow[0].levelno == logging.WARNING and slow[0].fields["route"] == "/predict"

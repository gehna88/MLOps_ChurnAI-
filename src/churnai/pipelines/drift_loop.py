"""The closed loop: drift alert -> retrain -> A/B test -> promote only if the challenger wins.

Run with ``make drift-loop`` (after ``make train``, which picks the model configuration).

The dataset is ordered by a drift scenario (``drift_loop.scenario``, default ``gradual_drift``)
and cut into slices. Slice S1 is "last year": the champion is trained on it. Every later row is
"live traffic", sent in batches through the real API routes:

1. **Monitor.** The champion serves the traffic alone. After each batch ``GET /drift/alerts``
   reports the drift level; the loop waits for the first ``drift`` alert.
2. **Retrain.** A challenger is trained on S1 plus every customer seen so far (their outcomes
   are assumed known by now) and registered with the ``challenger`` alias.
3. **A/B test.** The API now serves both: each new customer is routed by a hash of their ID,
   and their real outcome is reported on ``POST /feedback``. ``GET /ab/results`` applies the
   decision rule fixed before the test (power for ``min_detectable_recall_diff``).
4. **Promote.** Only on ``promote_B`` do the MLflow aliases swap; otherwise the champion stays.

Everything is logged to the MLflow experiment ``drift-loop`` under the registered model
``churnai-drift-loop`` (never the served model's), and written to ``reports/drift_loop/``:
``results.json``, ``drift_loop.md`` and ``timeline.png``.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churnai.api.ab import CUSTOMER_ID_HEADER, VARIANT_A
from churnai.config import Settings
from churnai.data.schema import API_TO_COLUMN, FEATURE_COLUMNS, TARGET
from churnai.exceptions import ConfigError
from churnai.logging_utils import configure_logging, get_logger, preserve_logging
from churnai.models.bundle import ModelBundle, ModelMetadata
from churnai.models.evaluation import compute_metrics
from churnai.models.factory import ModelSpec
from churnai.models.tracking import MlflowTracker
from churnai.models.training import predict_positive, sample_background
from churnai.monitoring import drift_plots as plots
from churnai.monitoring.alerts import LEVEL_DRIFT, SEVERITY
from churnai.monitoring.drift import ReferenceProfile
from churnai.monitoring.drift_study import (
    fit_step_model,
    load_study_data,
    make_slices,
    order_rows,
    resolve_model_spec,
)
from churnai.pipelines import ab_online
from churnai.pipelines._cli import exit_with, run_cli

logger = get_logger(__name__)

RESULTS_FILE = "results.json"
REPORT_FILE = "drift_loop.md"
TIMELINE_PLOT = "timeline.png"
CHAMPION_FILE = "champion.joblib"
NOISY_LOGGERS = ("churnai.api", "httpx")
PHASE_MONITOR = "monitor"
PHASE_AB = "ab_test"


@dataclass
class BatchRecord:
    batch: int
    phase: str
    customers: int
    customers_seen: int
    slice: int  # the slice most of the batch came from (2 = S2, ...)
    level: str
    max_psi: float | None
    drifted_features: list[str]
    warning_features: list[str]


@contextmanager
def _quiet_requests() -> Iterator[None]:
    """One log line per replayed request is noise; drift alerts still show."""
    previous = {name: logging.getLogger(name).level for name in NOISY_LOGGERS}
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        yield
    finally:
        for name, level in previous.items():
            logging.getLogger(name).setLevel(level)


def _payloads(rows: pd.DataFrame) -> list[dict[str, Any]]:
    renamed = rows[list(API_TO_COLUMN.values())].rename(
        columns={column: api for api, column in API_TO_COLUMN.items()}
    )
    return renamed.to_dict(orient="records")


def _loop_settings(settings: Settings, out_dir: Path) -> Settings:
    """Serve with A/B logs in the loop's folder and the loop's split, never the real logs."""
    loop = settings.drift_loop
    ab = settings.ab_test.model_copy(update={
        "enabled": True,
        "split_pct": loop.split_pct,
        "predictions_log": out_dir / "ab_predictions.jsonl",
        "feedback_log": out_dir / "ab_feedback.jsonl",
        "min_detectable_recall_diff": loop.min_detectable_recall_diff,
    })
    monitoring = settings.monitoring.model_copy(update={"latency_log": None})
    return settings.model_copy(update={"ab_test": ab, "monitoring": monitoring})


def make_loop_tracker(settings: Settings) -> MlflowTracker:
    loop = settings.drift_loop
    return MlflowTracker(
        tracking_uri=settings.mlflow_tracking_uri,
        artifact_uri=settings.mlflow_artifact_uri,
        experiment=loop.experiment_name,
        registered_model=loop.registered_model_name,
        champion_alias=settings.mlflow.champion_alias,
        pip_requirements=settings.resolve(settings.mlflow.pip_requirements),
    )


def train_bundle(
    spec: ModelSpec, rows: pd.DataFrame, name: str, settings: Settings,
    tracker: MlflowTracker, alias: str,
) -> ModelBundle:
    """Train ``spec`` on ``rows``, log it as a nested MLflow run, register it under ``alias``."""
    X, y = rows[list(FEATURE_COLUMNS)], rows[TARGET]
    model = fit_step_model(spec, X, y, settings)
    cv_metrics = compute_metrics(y.to_numpy(), model.oof_proba, model.threshold)
    example = X.head(3).astype({c: "float64" for c in X.select_dtypes("number").columns})
    with tracker.run(name, tags={"role": alias, "estimator": spec.estimator}, nested=True) as run_id:
        tracker.log_params({"estimator": spec.estimator, "train_rows": len(rows),
                            "threshold": model.threshold, **spec.params})
        tracker.log_metrics(cv_metrics, prefix="cv_")
        tracker.log_model(model.pipeline, example)
    version = tracker.register(run_id, alias=alias)
    metadata = ModelMetadata(
        model_name=name,
        estimator=spec.estimator,
        threshold=model.threshold,
        params=spec.params,
        cv_metrics=cv_metrics,
        test_metrics={},
        mlflow_run_id=run_id,
        registered_version=version,
    )
    reference = ReferenceProfile.fit(X, predict_positive(model.pipeline, X), settings.monitoring.psi_bins)
    seed = settings.project.random_seed
    bundle = ModelBundle(model.pipeline, metadata, reference,
                         sample_background(X, settings.explain.background_size, seed))
    with tempfile.TemporaryDirectory() as tmp:
        tracker.log_bundle(run_id, bundle.save(Path(tmp) / f"{name}.joblib"))
    logger.info("Trained %s on %d rows (CV ROC-AUC %.3f, recall %.3f), registered v%s as '%s'",
                name, len(rows), cv_metrics["roc_auc"], cv_metrics["recall"], version, alias)
    return bundle


def _record(batch: int, phase: str, rows: pd.DataFrame, seen: int, alerts: dict[str, Any]) -> BatchRecord:
    champion = alerts["variants"][VARIANT_A]
    psi = [v for v in [*champion.get("feature_psi", {}).values()] if v is not None]
    return BatchRecord(
        batch=batch,
        phase=phase,
        customers=len(rows),
        customers_seen=seen,
        slice=int(rows["_slice"].mode().iloc[0]),
        level=champion["level"],
        max_psi=round(max(psi), 4) if psi else None,
        drifted_features=champion["drifted_features"],
        warning_features=champion["warning_features"],
    )


def _batches(rows: pd.DataFrame, size: int) -> Iterator[pd.DataFrame]:
    for start in range(0, len(rows), size):
        yield rows.iloc[start:start + size]


def monitor(
    client: Any, traffic: pd.DataFrame, batch_size: int, log: list[BatchRecord]
) -> int | None:
    """Serve batches until the first drift alert. Returns the number of customers served then."""
    seen = 0
    for batch in _batches(traffic, batch_size):
        client.post("/predict/batch", json={"customers": _payloads(batch)}).raise_for_status()
        seen += len(batch)
        alerts = client.get("/drift/alerts").json()
        record = _record(len(log) + 1, PHASE_MONITOR, batch, seen, alerts)
        log.append(record)
        logger.info("Batch %d (S%d, %d customers seen): drift level %s, max PSI %s",
                    record.batch, record.slice, seen, record.level, record.max_psi)
        if SEVERITY[record.level] >= SEVERITY[LEVEL_DRIFT]:
            return seen
    return None


def ab_test(
    client: Any, traffic: pd.DataFrame, batch_size: int, log: list[BatchRecord], offset: int
) -> dict[str, Any]:
    """Route each customer through the A/B split, report their outcome, then read the verdict."""
    seen = offset
    for batch in _batches(traffic, batch_size):
        for customer_id, payload, exited in zip(
            batch["_customer_id"], _payloads(batch), batch[TARGET].astype(int), strict=True
        ):
            headers = {CUSTOMER_ID_HEADER: customer_id}
            client.post("/predict", json=payload, headers=headers).raise_for_status()
            client.post("/feedback", json={"customer_id": customer_id, "exited": int(exited)}
                        ).raise_for_status()
        seen += len(batch)
        log.append(_record(len(log) + 1, PHASE_AB, batch, seen, client.get("/drift/alerts").json()))
    return client.get("/ab/results").json()


def _traffic(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """S1 (the champion's training data) and every later row as ordered live traffic."""
    loop, study = settings.drift_loop, settings.drift_study
    try:
        scenario = study.scenario(loop.scenario)
    except KeyError as exc:
        raise ConfigError(f"drift_loop.scenario '{loop.scenario}' is not a drift_study scenario") from exc
    data = order_rows(load_study_data(settings), scenario, list(study.drift_features),
                      settings.project.random_seed)
    slices = make_slices(data, loop.n_slices)
    for i, part in enumerate(slices, start=1):
        part["_slice"] = i
    traffic = pd.concat(slices[1:], ignore_index=True)
    traffic["_customer_id"] = [f"c{i:05d}" for i in range(len(traffic))]
    return slices[0], traffic


def _publish(staging: Path, final: Path) -> None:
    shutil.rmtree(final, ignore_errors=True)
    final.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(staging, final)


def run(settings: Settings, tracker: MlflowTracker | None = None) -> dict[str, Any]:
    from fastapi.testclient import TestClient  # needs httpx, a dev-only dependency

    from churnai.api.app import create_app

    loop = settings.drift_loop
    spec = resolve_model_spec(settings)
    tracker = tracker or make_loop_tracker(settings)
    initial, traffic = _traffic(settings)
    champion_alias, challenger_alias = settings.mlflow.champion_alias, settings.mlflow.challenger_alias
    log: list[BatchRecord] = []
    final_dir = settings.resolve(loop.output_dir)

    with tempfile.TemporaryDirectory() as tmp, tracker.run(
        "drift_loop", tags={"scenario": loop.scenario, "model": spec.name}
    ) as loop_run_id:
        out = Path(tmp)
        served = _loop_settings(settings, out)
        tracker.log_params({"scenario": loop.scenario, "n_slices": loop.n_slices, "model": spec.name,
                            "batch_size": loop.batch_size, "split_pct": loop.split_pct,
                            "min_detectable_recall_diff": loop.min_detectable_recall_diff,
                            "psi_warning_threshold": settings.monitoring.psi_warning_threshold,
                            "psi_alert_threshold": settings.monitoring.psi_alert_threshold})

        # 1. The champion, trained on S1, serves drifting traffic alone until a drift alert.
        champion = train_bundle(spec, initial, "champion", settings, tracker, champion_alias)
        with preserve_logging(), _quiet_requests(), TestClient(create_app(served.model_copy(update={
            "ab_test": served.ab_test.model_copy(update={"enabled": False})}), champion)) as client:
            alert_at = monitor(client, traffic, loop.batch_size, log)
        for record in log:
            tracker.log_metrics({"max_psi": record.max_psi or 0.0,
                                 "drift_level": float(SEVERITY[record.level])}, step=record.batch)

        decision: dict[str, Any] = {"alert_batch": None, "verdict": None, "promoted": False}
        challenger: ModelBundle | None = None
        if alert_at is None:
            logger.info("No drift alert over %d customers: no retraining needed.", len(traffic))
        else:
            decision["alert_batch"] = log[-1].batch
            decision["alert_after_customers"] = alert_at
            logger.warning("Drift alert after %d customers (batch %d): retraining a challenger.",
                           alert_at, log[-1].batch)

            # 2. Retrain on everything seen so far; register it as the challenger.
            seen = pd.concat([initial, traffic.iloc[:alert_at]], ignore_index=True)
            challenger = train_bundle(spec, seen, "challenger", settings, tracker, challenger_alias)

            # 3. A/B test on the traffic that follows.
            remaining = traffic.iloc[alert_at:]
            with preserve_logging(), _quiet_requests(), \
                    TestClient(create_app(served, champion, challenger)) as client:
                result = ab_test(client, remaining, loop.batch_size, log, alert_at)
            decision.update(verdict=result["verdict"], ab=result)
            logger.info("A/B verdict after %d customers: %s", result.get("customers", 0), result["verdict"])

            # 4. Promote only if the challenger won.
            if result["verdict"] == ab_online.VERDICT_PROMOTE:
                decision["registry"] = tracker.promote(challenger_alias)
                decision["promoted"] = True
            winner = challenger if decision["promoted"] else champion
            winner.save(out / CHAMPION_FILE)
            _log_ab(tracker, result, decision)

        results = {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "scenario": loop.scenario,
            "model": spec.name,
            "registered_model": loop.registered_model_name,
            "mlflow_run_id": loop_run_id,
            "initial_rows": len(initial),
            "traffic_rows": len(traffic),
            "batch_size": loop.batch_size,
            "split_pct": loop.split_pct,
            "psi_warning_threshold": settings.monitoring.psi_warning_threshold,
            "psi_alert_threshold": settings.monitoring.psi_alert_threshold,
            "models": {
                "champion": champion.metadata.to_dict(),
                "challenger": challenger.metadata.to_dict() if challenger else None,
            },
            "batches": [asdict(r) for r in log],
            **decision,
        }
        (out / RESULTS_FILE).write_text(json.dumps(results, indent=2, default=_json), encoding="utf-8")
        plots.plot_drift_loop(results, out / TIMELINE_PLOT)
        write_report(results, out / REPORT_FILE)
        for name in (RESULTS_FILE, REPORT_FILE, TIMELINE_PLOT):
            tracker.log_artifact(out / name)
        for name in ("ab_predictions.jsonl", "ab_feedback.jsonl"):
            (out / name).unlink(missing_ok=True)  # the A/B logs: summarised in results.json
        _publish(out, final_dir)

    logger.info("Drift loop finished: %s. Report: %s", _summary(results), final_dir / REPORT_FILE)
    return results


def _json(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _log_ab(tracker: MlflowTracker, result: dict[str, Any], decision: dict[str, Any]) -> None:
    metrics = {"alert_after_customers": float(decision["alert_after_customers"]),
               "promoted": float(decision["promoted"])}
    for arm in ("a", "b"):
        if arm in result:
            metrics.update({f"{arm}_{k}": float(result[arm][k])
                            for k in ("customers", "churners", "recall", "cost_per_customer")})
    for key in ("recall_diff", "recall_p_value"):
        if key in result:
            metrics[key] = float(result[key])
    tracker.log_metrics(metrics)


def _summary(results: dict[str, Any]) -> str:
    if results["alert_batch"] is None:
        return "no drift alert, champion kept"
    action = "challenger promoted" if results["promoted"] else "champion kept"
    return f"drift alert at batch {results['alert_batch']}, A/B verdict {results['verdict']}, {action}"


def write_report(results: dict[str, Any], path: Path) -> Path:
    warning, alert = results["psi_warning_threshold"], results["psi_alert_threshold"]
    champion = results["models"]["champion"]
    lines = [
        "# Drift -> retrain -> A/B loop",
        "",
        f"Generated {results['generated_at']}, scenario `{results['scenario']}`, model "
        f"configuration `{results['model']}`.",
        "",
        f"**Outcome:** {_summary(results)}.",
        "",
        f"![Timeline]({TIMELINE_PLOT})",
        "",
        "## 1. Monitor",
        "",
        f"The champion (`{champion['version']}`) was trained on slice S1 ({results['initial_rows']:,} "
        f"customers). The next {results['traffic_rows']:,} customers arrived as live traffic in batches "
        f"of {results['batch_size']}, and `GET /drift/alerts` was read after each batch (warning above "
        f"PSI {warning:g}, drift above {alert:g}).",
        "",
        "| Batch | Phase | From slice | Customers seen | Level | Max PSI | Drifted features |",
        "|---|---|---|---|---|---|---|",
    ]
    for b in results["batches"]:
        psi = "-" if b["max_psi"] is None else f"{b['max_psi']:.3f}"
        lines.append(f"| {b['batch']} | {b['phase']} | S{b['slice']} | {b['customers_seen']:,} | "
                     f"{b['level']} | {psi} | {', '.join(b['drifted_features']) or '-'} |")
    if results["alert_batch"] is None:
        lines += ["", "No drift alert fired, so nothing was retrained."]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    ab, challenger = results["ab"], results["models"]["challenger"]
    lines += [
        "",
        "## 2. Retrain",
        "",
        f"The first drift alert fired at batch {results['alert_batch']}, after "
        f"{results['alert_after_customers']:,} customers. A challenger (`{challenger['version']}`) was "
        f"trained on S1 plus those customers and registered with the `challenger` alias.",
        "",
        "## 3. A/B test",
        "",
        f"The following customers were split {100 - results['split_pct']}/{results['split_pct']} "
        "between champion (A) and challenger (B) by a hash of their ID, and their outcomes were "
        f"reported on `POST /feedback`. Verdict from `GET /ab/results`: **{ab['verdict']}**.",
        "",
    ]
    if "a" in ab:
        a, b = ab["a"], ab["b"]
        lines += [
            "| | A (champion) | B (challenger) |",
            "|---|---|---|",
            f"| Customers | {a['customers']:,} | {b['customers']:,} |",
            f"| Churners | {a['churners']:,} | {b['churners']:,} |",
            f"| Recall | {a['recall']:.3f} | {b['recall']:.3f} |",
            f"| Precision | {a['precision']:.3f} | {b['precision']:.3f} |",
            f"| ROC-AUC | {a['roc_auc']:.3f} | {b['roc_auc']:.3f} |",
            f"| Cost per customer | {a['cost_per_customer']:.2f} | {b['cost_per_customer']:.2f} |",
            "",
            f"- Rule: {ab['rule']}.",
            f"- Power: {ab['plan']['required_churners_per_arm']} churners per arm needed; "
            f"{'reached' if ab['powered'] else 'not reached'}.",
            f"- Recall B - A: {ab['recall_diff']:+.3f} "
            f"(z = {ab['recall_z']:.2f}, p = {ab['recall_p_value']:.4f}).",
            f"- Cost per customer B - A: {ab['cost_diff']['mean']:+.2f} "
            f"(95% CI {ab['cost_diff']['ci_low']:.2f} to {ab['cost_diff']['ci_high']:.2f}).",
        ]
    registry = results.get("registry")
    lines += [
        "",
        "## 4. Promote",
        "",
        (f"The challenger won: MLflow alias `champion` moved to v{registry['champion_version']} "
         f"(the old champion, v{registry['previous_champion_version']}, is now `challenger`)."
         if results["promoted"] else
         "The challenger did not win, so the champion stays and the aliases are unchanged."),
        f"The model serving next is saved as `{CHAMPION_FILE}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    def runner(settings: Settings) -> dict[str, Any]:
        configure_logging(fmt="text")
        return run(settings)

    runner.__module__ = __name__
    exit_with(run_cli("Drift -> retrain -> A/B -> promote loop on simulated drifting traffic.", runner))


if __name__ == "__main__":
    main()

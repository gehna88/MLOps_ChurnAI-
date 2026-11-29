"""Act on the A/B verdict: promote the challenger only when it has won.

Run with ``make ab-promote`` (local A/B logs) or ``make ab-promote AB_ARGS="--url $URL"``
(the live service's ``GET /ab/results``), after the A/B test has collected outcomes.

* ``promote_B``: the MLflow aliases swap (the challenger's version becomes ``champion``, the
  old champion becomes ``challenger``), ``models/model.joblib`` and ``models/ab/`` are
  refreshed from the aliases, and ``configs/promoted_champion.yaml`` names the winner. Commit
  that file: CI retrains on every merge, and training keeps the promoted candidate as champion.
* ``keep_A``, ``inconclusive_underpowered`` or ``insufficient_data``: nothing changes.

Every decision is logged to the MLflow experiment ``churnai-ab`` (run ``ab_decision``) and
written to ``reports/ab_decision.json``. ``--dry-run`` reports without promoting.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from churnai.api.ab import VARIANT_A
from churnai.config import Settings
from churnai.exceptions import ChurnAIError
from churnai.logging_utils import get_logger
from churnai.models.bundle import ModelBundle
from churnai.models.tracking import MlflowTracker, make_tracker
from churnai.pipelines import ab_online, fetch_ab_bundles
from churnai.pipelines._cli import exit_with, run_cli

logger = get_logger(__name__)

DECISION_FILE = Path("reports/ab_decision.json")
HTTP_TIMEOUT_SECONDS = 60
ARM_METRICS = ("customers", "churners", "recall", "precision", "roc_auc", "cost_per_customer")


def results_from_url(url: str) -> dict[str, Any]:
    endpoint = f"{url.rstrip('/')}/ab/results"
    if not endpoint.startswith(("https://", "http://")):
        raise ChurnAIError(f"Not an http(s) URL: {url}")
    try:
        with urllib.request.urlopen(endpoint, timeout=HTTP_TIMEOUT_SECONDS) as response:
            return json.load(response)
    except OSError as exc:
        raise ChurnAIError(f"Could not read {endpoint}: {exc}") from exc


def results_from_logs(settings: Settings) -> dict[str, Any]:
    champion = ModelBundle.load(settings.ab_bundle_path(VARIANT_A)).metadata
    return ab_online.evaluate(ab_online.read_outcomes(settings), champion.cv_metrics["recall"], settings)


def write_promoted_champion(settings: Settings, model_name: str, decision: dict[str, Any]) -> Path:
    """Commit this file: CI's training then keeps the winner as champion instead of re-picking."""
    path = settings.resolve(settings.training.promoted_champion_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "# Written by `make ab-promote`: this candidate won its A/B test, so training keeps it as\n"
        "# champion instead of re-picking by CV score. Delete the file to go back to CV selection.\n"
        + yaml.safe_dump({"champion": model_name, "promoted_at": decision["decided_at"],
                          "verdict": decision["verdict"], "source": decision["source"]}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def _log_decision(tracker: MlflowTracker, result: dict[str, Any], decision: dict[str, Any]) -> None:
    with tracker.run("ab_decision", tags={"type": "ab_decision", "verdict": result["verdict"],
                                           "promoted": str(decision["promoted"])}):
        tracker.log_params({"verdict": result["verdict"], "source": decision["source"],
                            "promoted": decision["promoted"]})
        metrics = {"customers": float(result.get("customers", 0))}
        for arm in ("a", "b"):
            if arm in result:
                metrics.update({f"{arm}_{k}": float(result[arm][k]) for k in ARM_METRICS})
        for key in ("recall_diff", "recall_p_value"):
            if key in result:
                metrics[key] = float(result[key])
        tracker.log_metrics(metrics)
        tracker.log_dict(decision, "ab_decision.json")


def run(
    settings: Settings, url: str | None = None, dry_run: bool = False,
    tracker: MlflowTracker | None = None,
) -> dict[str, Any]:
    result = results_from_url(url) if url else results_from_logs(settings)
    verdict = result["verdict"]
    tracker = tracker or make_tracker(settings, settings.mlflow.ab_experiment)
    decision: dict[str, Any] = {
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": url or "local A/B logs",
        "verdict": verdict,
        "promoted": False,
        "dry_run": dry_run,
        "result": result,
    }
    if verdict == ab_online.VERDICT_PROMOTE and not dry_run:
        decision["registry"] = tracker.promote(settings.mlflow.challenger_alias)
        tracker.fetch_bundle(settings.mlflow.champion_alias, settings.model_path)
        fetch_ab_bundles.run(settings, tracker)
        decision["promoted"] = True
        winner = ModelBundle.load(settings.model_path).metadata
        decision["served_next"] = winner.version
        promoted_file = write_promoted_champion(settings, winner.model_name, decision)
        decision["promoted_champion_file"] = str(promoted_file)
        logger.info("Challenger promoted: %s is the new champion. Rebuild and deploy to serve it.",
                    decision["served_next"])
    else:
        logger.info("Verdict %s: the champion stays.%s", verdict, " (dry run)" if dry_run else "")
    _log_decision(tracker, result, decision)
    path = settings.resolve(DECISION_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2, default=str), encoding="utf-8")
    return decision


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--url", default=None, help="Live service URL; default: local A/B logs")
    parser.add_argument("--dry-run", action="store_true")
    args, rest = parser.parse_known_args(sys.argv[1:] if argv is None else argv)

    def runner(settings: Settings) -> dict[str, Any]:
        return run(settings, url=args.url, dry_run=args.dry_run)

    runner.__module__ = __name__
    exit_with(run_cli("Promote the A/B challenger if it won (options: --url URL, --dry-run).",
                      runner, rest))


if __name__ == "__main__":
    main()

"""Summarise the API latency log, per route.

Run with ``make latency-report`` or ``python -m churnai.pipelines.latency_report`` after the
API has served traffic. It reads ``monitoring.latency_log`` (one JSON line per request,
written by the API) and writes ``reports/latency_report.md`` and ``reports/latency_report.json``:
request count, error count, average, p50/p95/p99 and max latency per route, the time spent
in the model, and the slowest requests.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from churnai.config import Settings
from churnai.exceptions import ChurnAIError
from churnai.logging_utils import get_logger
from churnai.monitoring.metrics import HTTP_ERROR_STATUS, latency_summary
from churnai.pipelines._cli import exit_with, run_cli

logger = get_logger(__name__)

REPORT_MD = Path("reports/latency_report.md")
REPORT_JSON = Path("reports/latency_report.json")
SLOWEST = 10


def read_log(path: Path) -> list[dict[str, Any]]:
    """The latency records, skipping lines that are not valid JSON (e.g. cut off by a crash)."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def summarise(records: list[dict[str, Any]], slow_ms: float) -> dict[str, Any]:
    latency: defaultdict[str, list[float]] = defaultdict(list)
    model: defaultdict[str, list[float]] = defaultdict(list)
    errors: defaultdict[str, int] = defaultdict(int)
    for r in records:
        latency[r["route"]].append(r["latency_ms"])
        if r.get("model_ms") is not None:
            model[r["route"]].append(r["model_ms"])
        if r["status"] >= HTTP_ERROR_STATUS:
            errors[r["route"]] += 1
    routes = {
        route: {**latency_summary(values), "errors": errors[route],
                "model": latency_summary(model[route]) if model[route] else None}
        for route, values in sorted(latency.items())
    }
    slowest = sorted(records, key=lambda r: r["latency_ms"], reverse=True)[:SLOWEST]
    return {
        "requests": len(records),
        "first": records[0]["timestamp"] if records else None,
        "last": records[-1]["timestamp"] if records else None,
        "slow_request_ms": slow_ms,
        "slow_requests": sum(r["latency_ms"] > slow_ms for r in records),
        "overall": latency_summary([r["latency_ms"] for r in records]),
        "routes": routes,
        "slowest": slowest,
    }


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.1f}"


def write_markdown(summary: dict[str, Any], path: Path) -> Path:
    lines = [
        "# API latency report",
        "",
        f"{summary['requests']:,} requests from {summary['first']} to {summary['last']}. "
        f"{summary['slow_requests']} slower than {summary['slow_request_ms']:g} ms.",
        "",
        "| Route | Requests | Errors | Avg ms | p50 ms | p95 ms | p99 ms | Max ms "
        "| Model avg ms | Model p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for route, s in summary["routes"].items():
        m = s["model"] or {}
        lines.append(
            f"| `{route}` | {s['count']:,} | {s['errors']} | {_ms(s['avg_ms'])} | {_ms(s['p50_ms'])} | "
            f"{_ms(s['p95_ms'])} | {_ms(s['p99_ms'])} | {_ms(s['max_ms'])} | "
            f"{_ms(m.get('avg_ms'))} | {_ms(m.get('p95_ms'))} |"
        )
    lines += ["", f"## {SLOWEST} slowest requests", "",
              "| Time | Route | Status | Latency ms | Model ms | Request ID |", "|---|---|---|---|---|---|"]
    for r in summary["slowest"]:
        lines.append(f"| {r['timestamp']} | `{r['route']}` | {r['status']} | {_ms(r['latency_ms'])} | "
                     f"{_ms(r.get('model_ms'))} | `{r['request_id']}` |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(settings: Settings) -> dict[str, Any]:
    configured = settings.monitoring.latency_log
    if configured is None:
        raise ChurnAIError("monitoring.latency_log is off (null): there is no latency log to read")
    log = settings.resolve(configured)
    if not log.is_file():
        raise ChurnAIError(f"No latency log at {log}: start the API and send some requests first")
    summary = summarise(read_log(log), settings.monitoring.slow_request_ms)
    settings.resolve(REPORT_JSON).parent.mkdir(parents=True, exist_ok=True)
    settings.resolve(REPORT_JSON).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = write_markdown(summary, settings.resolve(REPORT_MD))
    logger.info("Latency report for %d requests: %s", summary["requests"], md)
    for route, s in summary["routes"].items():
        logger.info("%-22s n=%-6d avg %s ms  p95 %s ms",
                    route, s["count"], _ms(s["avg_ms"]), _ms(s["p95_ms"]))
    return summary


def main() -> None:
    exit_with(run_cli("Summarise the API latency log per route.", run))


if __name__ == "__main__":
    main()

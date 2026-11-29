"""Drift alerts: turn the live drift report into warning and drift alerts.

Levels, from the :class:`~churnai.monitoring.drift.DriftMonitor` report:

* ``ok``       every PSI at or below ``psi_warning_threshold`` (0.1)
* ``warning``  some PSI above the warning threshold, none above ``psi_alert_threshold`` (0.2)
* ``drift``    some feature PSI, or the prediction PSI, above the alert threshold

An alert is raised when the level rises (ok -> warning -> drift), and repeated while it
stays raised at most once per cooldown. When the level falls back to ok, one
``drift_resolved`` record is kept. A window that is still too small changes nothing.

Every alert is one structured log line with ``event=drift_alert``: WARNING for a warning,
ERROR for drift. Azure's log stream shows it, and an Azure Monitor alert rule on it can
email the team. The latest records are also kept in memory for ``GET /drift/alerts``.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from churnai.logging_utils import get_logger
from churnai.monitoring.drift import DriftMonitor, DriftReport

logger = get_logger(__name__)

LEVEL_OK = "ok"
LEVEL_WARNING = "warning"
LEVEL_DRIFT = "drift"
SEVERITY = {LEVEL_OK: 0, LEVEL_WARNING: 1, LEVEL_DRIFT: 2}

EVENT_ALERT = "drift_alert"
EVENT_RESOLVED = "drift_resolved"

_LEVEL_OF_STATUS = {
    DriftMonitor.STATUS_OK: LEVEL_OK,
    DriftMonitor.STATUS_WARNING: LEVEL_WARNING,
    DriftMonitor.STATUS_DRIFT: LEVEL_DRIFT,
}


def level_of(report: DriftReport) -> str | None:
    """Alert level of a report, or None while the window is too small to judge."""
    return _LEVEL_OF_STATUS.get(report.status)


def worst_level(levels: list[str]) -> str:
    return max(levels, key=SEVERITY.__getitem__, default=LEVEL_OK)


@dataclass(frozen=True)
class DriftAlert:
    timestamp: str
    event: str
    level: str
    variant: str
    model_version: str
    window_size: int
    drifted_features: dict[str, float]  # PSI above the alert threshold
    warning_features: dict[str, float]  # PSI above the warning threshold only
    prediction_psi: float | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _message(level: str, variant: str, report: DriftReport) -> str:
    if level == LEVEL_OK:
        return f"Drift resolved on variant {variant}: every PSI is back below the warning threshold."
    features = report.drifted_features if level == LEVEL_DRIFT else report.warning_features
    named = ", ".join(features) if features else "the predicted probabilities"
    action = "retrain and A/B test a challenger" if level == LEVEL_DRIFT else "keep watching"
    title = "Data drift" if level == LEVEL_DRIFT else "Drift warning"
    return f"{title} on variant {variant}: {named} shifted ({action})."


class DriftAlerter:
    """Raises, de-duplicates and remembers drift alerts for one served model (thread-safe)."""

    def __init__(
        self,
        variant: str,
        cooldown_seconds: float,
        history_size: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.variant = variant
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._level = LEVEL_OK
        self._last_alert_at: float | None = None
        self._history: deque[DriftAlert] = deque(maxlen=history_size)
        self._lock = threading.Lock()

    @property
    def level(self) -> str:
        with self._lock:
            return self._level

    def history(self) -> list[dict[str, Any]]:
        """Newest first."""
        with self._lock:
            return [a.to_dict() for a in reversed(self._history)]

    def check(self, report: DriftReport, model_version: str) -> DriftAlert | None:
        """Update the level from a fresh report; return the alert raised, if any."""
        level = level_of(report)
        if level is None:
            return None
        with self._lock:
            previous, self._level = self._level, level
            if level == LEVEL_OK:
                if previous == LEVEL_OK:
                    return None
                self._last_alert_at = None
                record = self._record(EVENT_RESOLVED, level, report, model_version)
            else:
                rising = SEVERITY[level] > SEVERITY[previous]
                now = self._clock()
                due = self._last_alert_at is None or now - self._last_alert_at >= self.cooldown_seconds
                if not (rising or due):
                    return None
                self._last_alert_at = now
                record = self._record(EVENT_ALERT, level, report, model_version)
            self._history.append(record)
        self._log(record)
        return record

    def _record(self, event: str, level: str, report: DriftReport, model_version: str) -> DriftAlert:
        psi = report.feature_psi
        return DriftAlert(
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            event=event,
            level=level,
            variant=self.variant,
            model_version=model_version,
            window_size=report.window_size,
            drifted_features={f: psi[f] for f in report.drifted_features},
            warning_features={f: psi[f] for f in report.warning_features},
            prediction_psi=report.prediction_psi,
            message=_message(level, self.variant, report),
        )

    @staticmethod
    def _log(alert: DriftAlert) -> None:
        log = {LEVEL_DRIFT: logger.error, LEVEL_WARNING: logger.warning}.get(alert.level, logger.info)
        # "level" would overwrite the log line's own level field, so it is sent as alert_level.
        fields = {("alert_level" if k == "level" else k): v for k, v in alert.to_dict().items()}
        log(alert.message, extra={"fields": fields})

"""Inference service: the boundary between HTTP and the model.

Routes stay thin; all model interaction (prediction, explanation, drift
recording and drift alerts) lives here so it can be unit-tested without HTTP.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd

from churnai.config import Settings
from churnai.explain.explainer import ChurnExplainer, Explanation
from churnai.logging_utils import get_logger
from churnai.models.bundle import ModelBundle
from churnai.monitoring.alerts import DriftAlerter
from churnai.monitoring.drift import DriftMonitor, DriftReport

logger = get_logger(__name__)

PROBA_DECIMALS = 4


@dataclass(frozen=True)
class Prediction:
    churn_probability: float
    churn_prediction: bool
    threshold: float
    model_version: str
    model_variant: str = "A"


class ModelService:
    def __init__(self, bundle: ModelBundle, settings: Settings, variant: str = "A") -> None:
        monitoring = settings.monitoring
        self.bundle = bundle
        self.variant = variant
        self.explainer = ChurnExplainer(bundle, top_k=settings.explain.top_k)
        self.drift = DriftMonitor(
            reference=bundle.reference,
            window_size=monitoring.drift_window_size,
            min_samples=monitoring.drift_min_samples,
            alert_threshold=monitoring.psi_alert_threshold,
            warning_threshold=monitoring.psi_warning_threshold,
        )
        self.alerts = DriftAlerter(variant, monitoring.alert_cooldown_seconds, monitoring.alert_history_size)
        self._check_every = monitoring.alert_check_every
        self._rows_since_check = 0
        self._check_lock = threading.Lock()

    @property
    def version(self) -> str:
        return self.bundle.metadata.version

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.bundle.predict_proba(X)
        self.drift.observe(X, proba)
        self._maybe_check_drift(len(X))
        return proba

    def check_drift(self) -> DriftReport:
        """Fresh drift report; raises (logs and remembers) an alert if the level calls for one."""
        report = self.drift.report()
        self.alerts.check(report, self.version)
        return report

    def _maybe_check_drift(self, rows: int) -> None:
        """Check every `alert_check_every` rows, so alerts fire from traffic alone."""
        with self._check_lock:
            self._rows_since_check += rows
            if self._rows_since_check < self._check_every:
                return
            self._rows_since_check = 0
        try:
            self.check_drift()
        except Exception:  # an alerting failure must never fail a prediction
            logger.exception("Drift check failed")

    def _to_predictions(self, proba: np.ndarray) -> list[Prediction]:
        labels = self.bundle.predict_label(proba)
        threshold = self.bundle.metadata.threshold
        return [
            Prediction(round(float(p), PROBA_DECIMALS), bool(lbl), threshold, self.version, self.variant)
            for p, lbl in zip(proba, labels, strict=True)
        ]

    def predict(self, X: pd.DataFrame) -> list[Prediction]:
        return self._to_predictions(self._score(X))

    def explain(self, X: pd.DataFrame) -> list[tuple[Prediction, Explanation]]:
        predictions = self.predict(X)
        return list(zip(predictions, self.explainer.explain(X), strict=True))

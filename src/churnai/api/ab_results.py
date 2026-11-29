"""Live A/B test results, under ``/ab``.

* ``GET /ab/results``  joins the exposure log (which variant answered each customer) with the
  outcomes reported on ``POST /feedback`` and applies the pre-registered decision rule:
  ``promote_B``, ``keep_A``, ``inconclusive_underpowered`` or ``insufficient_data``.

The verdict only reports; promotion is a separate, deliberate step (``make ab-promote``).
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from churnai.api.ab import VARIANT_A, ABExperiment

router = APIRouter(prefix="/ab", tags=["ab"])


@router.get("/results")
def ab_results(request: Request) -> dict[str, Any]:
    """The A/B verdict so far, with both arms' recall, cost per customer and the test statistics."""
    from churnai.pipelines import ab_online  # the analysis needs scipy and scikit-learn metrics

    experiment: ABExperiment | None = request.app.state.ab
    if experiment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No A/B test is running")
    settings = request.app.state.settings
    champion = experiment.services[VARIANT_A].bundle.metadata
    outcomes = ab_online.read_outcomes(settings)
    result = ab_online.evaluate(outcomes, champion.cv_metrics["recall"], settings)
    return {
        "split_pct": experiment.split_pct,
        "variants": {v: s.version for v, s in experiment.services.items()},
        **result,
    }

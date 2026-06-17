"""Invarianti del modello — Fase 4b.

Verifichiamo proprieta' di monotonicita' che il business si aspetta dal modello.
Non sono garantite teoricamente dal gradient boosting, ma DEVONO valere su
casi estremi: se non valessero, il modello sarebbe inutilizzabile per decisioni
di credito.
"""
from __future__ import annotations

import pandas as pd

# Stesso schema di colonne usato in pipeline.py / config.py.
ORDERED_COLS = [
    "MonthlyIncome",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
]


def _proba(pipeline, profile_dict: dict) -> float:
    df = pd.DataFrame([profile_dict])[ORDERED_COLS]
    return float(pipeline.predict_proba(df)[0, 1])


def test_more_90day_lates_does_not_decrease_risk(pipeline, base_profile):
    p_low = _proba(pipeline, {**base_profile, "NumberOfTimes90DaysLate": 0})
    p_high = _proba(pipeline, {**base_profile, "NumberOfTimes90DaysLate": 10})
    assert p_high >= p_low, (
        f"piu' ritardi 90+gg dovrebbero aumentare il rischio, ma "
        f"proba(0 lates)={p_low:.4f} > proba(10 lates)={p_high:.4f}"
    )


def test_more_debt_does_not_decrease_risk(pipeline, base_profile):
    p_low = _proba(pipeline, {**base_profile, "DebtRatio": 0.1})
    p_high = _proba(pipeline, {**base_profile, "DebtRatio": 50.0})
    assert p_high >= p_low, (
        f"piu' debito dovrebbe aumentare il rischio, ma "
        f"proba(low={p_low:.4f}) > proba(high={p_high:.4f})"
    )


def test_proba_in_unit_interval(pipeline, base_profile):
    p = _proba(pipeline, base_profile)
    assert 0.0 <= p <= 1.0


def test_pipeline_is_deterministic(pipeline, base_profile):
    # Stesso input -> stesso output: il modello e' fittato e fisso.
    p1 = _proba(pipeline, base_profile)
    p2 = _proba(pipeline, base_profile)
    assert p1 == p2

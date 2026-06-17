"""Schemi Pydantic per l'API CreditPulse — Fase 4a.

Convenzione:
  - i nomi dei campi Python sono snake_case (Pythonic);
  - gli alias JSON sono i nomi originali del dataset Give Me Some Credit
    (es. `NumberOfTime30-59DaysPastDueNotWorse`) -> il client puo' inviare
    direttamente quei nomi (utile per chi prova l'API con curl partendo
    dal CSV originale);
  - `populate_by_name=True` consente anche di usare i nomi Python.

Range di validazione: derivati dall'EDA (Fase 1b) per scartare input
implausibili. In particolare per le colonne di delinquency rifiutiamo
valori >= 96 perche' sono i sentinelli "unknown" del dataset, che il
preprocessing intercetta come NaN — l'API NON deve riceverli come input
valido da una UI o da un caller esterno.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class ApplicantProfile(BaseModel):
    """Profilo del richiedente.

    Tutti i campi obbligatori tranne MonthlyIncome e NumberOfDependents,
    che nel dataset originale hanno ~20% e ~3% di missing.
    """

    model_config = ConfigDict(populate_by_name=True, str_strip_whitespace=True)

    monthly_income: float | None = Field(
        default=None, ge=0.0, alias="MonthlyIncome",
        description="Reddito mensile in valuta locale. Puo' essere null se sconosciuto.",
    )
    age: int = Field(
        ..., ge=18, le=110, alias="age",
        description="Eta' del richiedente (anni). Range 18-110.",
    )
    n_times_30_59_days_late: int = Field(
        ..., ge=0, le=90, alias="NumberOfTime30-59DaysPastDueNotWorse",
        description="Numero di ritardi 30-59 gg. 0-90 (96/98 sono sentinelli vietati).",
    )
    n_times_60_89_days_late: int = Field(
        ..., ge=0, le=90, alias="NumberOfTime60-89DaysPastDueNotWorse",
    )
    n_times_90_days_late: int = Field(
        ..., ge=0, le=90, alias="NumberOfTimes90DaysLate",
    )
    revolving_utilization: float = Field(
        ..., ge=0.0, le=10.0, alias="RevolvingUtilizationOfUnsecuredLines",
        description="Rapporto utilizzato/disponibile su credito revolving. >1 = overlimit; rifiutiamo > 10 (outlier).",
    )
    debt_ratio: float = Field(
        ..., ge=0.0, le=100_000.0, alias="DebtRatio",
        description="Spese mensili / reddito mensile. Puo' essere molto alto in caso di reddito basso o non dichiarato.",
    )
    n_open_credit_lines_and_loans: int = Field(
        ..., ge=0, le=100, alias="NumberOfOpenCreditLinesAndLoans",
    )
    n_real_estate_loans_or_lines: int = Field(
        ..., ge=0, le=50, alias="NumberRealEstateLoansOrLines",
    )
    n_dependents: int | None = Field(
        default=None, ge=0, le=20, alias="NumberOfDependents",
    )

    def to_dataframe(self) -> pd.DataFrame:
        """DataFrame con 1 riga e i nomi colonna attesi dal pipeline (alias)."""
        return pd.DataFrame([self.model_dump(by_alias=True)])


class PredictionResponse(BaseModel):
    probability_default: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["default", "affidabile"]
    threshold_used: float = Field(..., ge=0.0, le=1.0)


class FactorOut(BaseModel):
    feature: str
    value: float | bool | int | None
    shap_value: float
    direction: Literal["increases risk", "reduces risk"]


class ExplainResponse(BaseModel):
    probability_default: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["default", "affidabile"]
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    factors: list[FactorOut]


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ModelMetrics(BaseModel):
    roc_auc: float
    brier: float
    expected_cost_at_optimal: int
    expected_cost_at_0_5: int


class TrainingInfo(BaseModel):
    n_train: int
    n_test: int
    prevalence_train: float
    prevalence_test: float
    random_state: int
    test_size: float


class ModelInfoResponse(BaseModel):
    model_name: str
    package_version: str
    threshold: float
    cost_fn: float
    cost_fp: float
    metrics: ModelMetrics
    training: TrainingInfo

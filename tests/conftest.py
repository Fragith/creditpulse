"""Fixture condivise per i test API + invarianti del modello."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def base_profile() -> dict:
    """Profilo valido di partenza, in chiavi alias (= nomi del dataset)."""
    return {
        "MonthlyIncome": 5000.0,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfTimes90DaysLate": 0,
        "RevolvingUtilizationOfUnsecuredLines": 0.3,
        "DebtRatio": 0.25,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfDependents": 2,
    }


@pytest.fixture(scope="session")
def client():
    """TestClient FastAPI con lifespan (carica/rigenera artifact al primo uso)."""
    from fastapi.testclient import TestClient

    from creditpulse.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def pipeline(client):
    """Pipeline sklearn caricata dallo stesso stato dell'app."""
    from creditpulse.api import _state
    return _state.pipeline

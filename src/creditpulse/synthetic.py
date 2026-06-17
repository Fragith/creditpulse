"""Dataset sintetico di fallback per CreditPulse.

Usato quando il dataset reale (Give Me Some Credit di Kaggle) non e' disponibile:
  - CI GitHub Actions (niente credenziali Kaggle)
  - Deploy Hugging Face Spaces (il CSV non e' versionato per vincolo TOS Kaggle)
  - Onboarding rapido senza setup Kaggle

Il dataset rispecchia lo schema GMC (10 feature + target SeriousDlqin2yrs, indice
anonimo come prima colonna) e introduce un SEGNALE strutturato: il target dipende
da ritardi + utilizzo credito + eta', cosi' il modello apprende qualcosa di
significativo e gli invarianti del modello (piu' ritardi -> rischio non inferiore)
sono verificabili. Non e' un sostituto del dataset reale per metriche
"di produzione" — e' uno specchio funzionale per far girare la pipeline end-to-end.

Stesso `random_state` (42) -> output deterministico.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_dataset(target: Path, n: int = 2000) -> None:
    """Scrive su disco un CSV compatibile con lo schema Give Me Some Credit."""
    rng = np.random.default_rng(42)

    income = rng.lognormal(8.5, 0.7, n)
    age = rng.integers(20, 85, n)
    late_30 = rng.poisson(0.3, n).clip(max=8)
    late_60 = rng.poisson(0.15, n).clip(max=6)
    late_90 = rng.poisson(0.1, n).clip(max=6)
    util = rng.beta(2, 5, n)
    debt = rng.beta(2, 4, n) * 2
    open_lines = rng.integers(0, 30, n)
    re_lines = rng.integers(0, 5, n)
    deps = rng.integers(0, 8, n)

    # Score di rischio latente: piu' ritardi e utilizzo -> piu' rischio.
    # L'eta' agisce leggermente in protezione (clienti piu' maturi).
    risk = (
        late_90 * 0.8
        + late_60 * 0.5
        + late_30 * 0.2
        + util * 0.6
        + debt * 0.1
        - age * 0.005
    )
    target_arr = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-(risk - 1.2)))).astype(int)

    income_arr = np.where(rng.uniform(0, 1, n) < 0.2, np.nan, income)
    deps_arr = np.where(rng.uniform(0, 1, n) < 0.03, np.nan, deps.astype(float))

    df = pd.DataFrame(
        {
            "SeriousDlqin2yrs": target_arr,
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30,
            "DebtRatio": debt,
            "MonthlyIncome": income_arr,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": re_lines,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60,
            "NumberOfDependents": deps_arr,
        }
    )
    df.index = np.arange(1, n + 1)
    df.index.name = ""
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target)

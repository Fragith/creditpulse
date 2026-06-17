"""EDA mirata su Give Me Some Credit.

Obiettivo: capire i problemi che condizioneranno il preprocessing in Fase 1c.
1) Sbilanciamento del target -> stratificare lo split, soglia diversa da 0.5
2) Valori mancanti       -> strategia di imputazione (median? + indicator?)
3) Outlier su MonthlyIncome e age -> winsorize/log per LR? GBM li tollera.

Niente modello qui: solo numeri e commenti.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "cs-training.csv"
TARGET = "SeriousDlqin2yrs"


def target_distribution(df: pd.DataFrame) -> None:
    print("\n--- TARGET: distribuzione di SeriousDlqin2yrs ---")
    counts = df[TARGET].value_counts().sort_index()
    pct = (counts / counts.sum() * 100).round(2)
    for v, c in counts.items():
        print(f"  classe {v}: {c:>7,}  ({pct[v]:.2f}%)")
    pos = int(counts.get(1, 0))
    neg = int(counts.get(0, 0))
    ratio = neg / max(pos, 1)
    print(f"  rapporto negativi:positivi = 1 : {1/ratio:.4f}   (uno ogni {ratio:.1f})")
    # Implicazioni operative:
    #   - StratifiedShuffleSplit / train_test_split(stratify=y)
    #   - niente 'accuracy' come metrica: AUC e Brier score
    #   - la soglia di decisione NON sara' 0.5 (vedi Fase 3: matrice di costo)


def missing_values(df: pd.DataFrame) -> None:
    print("\n--- MANCANTI per colonna ---")
    n = len(df)
    miss = df.isna().sum()
    pct = (miss / n * 100).round(2)
    out = (
        pd.DataFrame({"missing": miss, "pct": pct})
        .sort_values("missing", ascending=False)
    )
    out = out[out["missing"] > 0]
    if out.empty:
        print("  nessun mancante")
        return
    for col, row in out.iterrows():
        print(f"  {col:<32} {int(row['missing']):>7,}  ({row['pct']:.2f}%)")
    # Implicazioni:
    #   - MonthlyIncome (~20% mancanti): impute con mediana + indicator binario
    #     "income_missing" perche' l'assenza puo' essere informativa.
    #   - NumberOfDependents (~2%): impute semplice (mediana o 0).


def outliers_age(df: pd.DataFrame) -> None:
    print("\n--- OUTLIER su age ---")
    age = df["age"]
    print(
        f"  min={age.min()}  p1={age.quantile(0.01):.0f}  "
        f"p50={age.quantile(0.5):.0f}  p99={age.quantile(0.99):.0f}  "
        f"max={age.max()}"
    )
    print(f"  age == 0   : {(age == 0).sum()}   (errore di dato)")
    print(f"  age <  0   : {(age < 0).sum()}")
    print(f"  age <  18  : {(age < 18).sum()}   (eta' di firma contratto)")
    print(f"  age >  100 : {(age > 100).sum()}")
    # Implicazioni:
    #   - nel GMC e' noto 1 record con age=0 -> trattare come NaN e imputare.
    #   - mantenere age in scala originale: gli alberi non hanno bisogno di scaling.


def outliers_income(df: pd.DataFrame) -> None:
    print("\n--- OUTLIER su MonthlyIncome ---")
    inc = df["MonthlyIncome"].dropna()
    for q in (0.50, 0.75, 0.90, 0.95, 0.99, 0.999):
        print(f"  p{q*100:>5.1f}: {inc.quantile(q):>12,.0f}")
    print(f"  max     : {inc.max():>12,.0f}")
    print(f"  > 50,000  : {(inc > 50_000).sum():>6,} righe ({(inc > 50_000).mean()*100:.2f}%)")
    print(f"  > 100,000 : {(inc > 100_000).sum():>6,} righe")
    print(f"  == 0      : {(inc == 0).sum():>6,} righe (sospetto: vero zero o errore?)")
    # Implicazioni:
    #   - long tail estremo: p99 ~25k, max nell'ordine dei milioni.
    #   - per la baseline LOGISTIC REGRESSION: log1p o clip a un percentile alto.
    #   - per il GRADIENT BOOSTING: nessuna trasformazione, gli alberi sono robusti.


def delinquency_sentinels(df: pd.DataFrame) -> None:
    print("\n--- DELINQUENCY: valori sentinella 96 / 98 ---")
    cols = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ]
    for c in cols:
        s = df[c]
        n96 = int((s == 96).sum())
        n98 = int((s == 98).sum())
        print(
            f"  {c:<40}  ==96: {n96:>4}  ==98: {n98:>4}  "
            f"max(senza 96/98): {int(s[(s != 96) & (s != 98)].max())}"
        )
    # Implicazioni:
    #   - 96 e 98 sono codici sentinella ("unknown") del dataset, non frequenze reali.
    #   - in Fase 1c: convertire 96/98 -> NaN e passarli all'imputer.


def main() -> None:
    df = pd.read_csv(CSV, index_col=0)
    print(f"--- Dataset: {df.shape[0]:,} righe x {df.shape[1]} colonne ---")
    print(df.dtypes.to_string())

    target_distribution(df)
    missing_values(df)
    outliers_age(df)
    outliers_income(df)
    delinquency_sentinels(df)

    print(
        "\n--- RIASSUNTO problemi -> azioni in Fase 1c ---\n"
        "1) Target sbilanciato (~1:14)        -> split stratificato; AUC + Brier; soglia su costo (Fase 3)\n"
        "2) MonthlyIncome ~20% missing        -> median impute + indicator 'income_missing'\n"
        "3) NumberOfDependents ~2% missing    -> median impute\n"
        "4) age = 0 (1 record)                -> NaN + impute\n"
        "5) MonthlyIncome long tail (max=M)   -> log1p/clip per LR; GBM lascia stare\n"
        "6) Delinquency 96/98 sentinelle      -> 96/98 -> NaN, poi imputer\n"
    )


if __name__ == "__main__":
    main()

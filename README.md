# CreditPulse

> Servizio ML di credit scoring **deployato end-to-end**: modello tracciato con MLflow,
> esposto via FastAPI, containerizzato e raggiungibile a un URL pubblico.

🔗 **Demo live:** _(link Hugging Face Spaces — da aggiungere in Fase 6)_

---

## Cosa fa
Dato il profilo di un richiedente (reddito, esposizione debitoria, storico, anzianità
lavorativa), stima la **probabilità di default** e restituisce: uno score calibrato, una
decisione basata su una soglia tarata sul costo dell'errore, e la spiegazione dei fattori
che hanno determinato il risultato.

## Architettura
_(diagramma — da completare in Fase 6c; vedi PLAN.md per la versione ASCII)_

## Scelte di design (le difendo in colloquio)
- **Deployato, non in notebook** — endpoint vivo a un URL.
- **Soglia su matrice di costo** — un falso negativo costa più di un falso positivo: la
  soglia minimizza il costo atteso, non è 0.5. _(dettagli in Fase 3)_
- **Probabilità calibrate** — Platt/isotonic + reliability diagram. _(Fase 2)_
- **Ogni predizione spiegata** — SHAP top-k via endpoint `/explain`. _(Fase 3)_
- **Esperimenti tracciati** — confronto fra run MLflow. _(Fase 2)_

## Stack
scikit-learn · MLflow · SHAP · FastAPI + Pydantic · Docker · pytest · GitHub Actions · Hugging Face Spaces

## API
| Metodo | Endpoint      | Descrizione                          |
|--------|---------------|--------------------------------------|
| POST   | `/predict`    | profilo → probabilità default + classe |
| POST   | `/explain`    | top-k fattori SHAP                   |
| GET    | `/health`     | liveness                             |
| GET    | `/model-info` | versione modello + metriche chiave   |

## Come girare in locale
```bash
make install
make data          # scarica il dataset
make train         # addestra + logga su MLflow
make api           # avvia il servizio su http://localhost:7860
```

## MLflow
_(screenshot della UI — da aggiungere in Fase 6c)_

---

_Progetto di portfolio — Francesco Puggioni._

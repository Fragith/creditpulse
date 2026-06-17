# Prompt pronti per Claude Code — CreditPulse

Incolla un prompt alla volta. Tra una fase e l'altra: controlla l'output, fai commit, prosegui.

---

## Setup (primo messaggio)

> Leggi PLAN.md per il contesto completo. Stiamo costruendo CreditPulse seguendo quel
> piano. Lo scaffold del repo è già presente (cartelle, requirements.txt, .gitignore,
> Makefile, skeleton dei file). Controlla la struttura esistente, dimmi se la condividi
> o cosa cambieresti, e poi fermati: parto fase per fase dai prompt che ti do io.

---

## Fase 1 — Dati & baseline

**1a**
> Implementa `scripts/download_data.py`: scarica il dataset Give Me Some Credit e lo
> salva in `data/raw/` (già in .gitignore). Gestisci il caso file già presente (non
> riscaricare). Spiegami da dove prende i dati e l'eventuale vincolo di licenza.

**1b**
> Crea `notebooks/01_eda.py` con EDA mirata: distribuzione del target (verifica lo
> sbilanciamento), valori mancanti per colonna, outlier su reddito ed età. Documenta i
> problemi in commenti — niente modello ancora.

**1c**
> Implementa il preprocessing come pipeline scikit-learn riutilizzabile in
> `src/creditpulse/pipeline.py`: imputazione mancanti, gestione outlier, scaling se
> serve. Poi in `src/creditpulse/train_baseline.py` addestra una logistic regression
> (baseline interpretabile) con split stratificato e SENZA leakage: il preprocessing si
> fitta solo sul train, dentro la pipeline. Stampa AUC, precision, recall sul test.
> ⚠️ Verifico io che non ci sia leakage: mostrami dove avviene il fit del preprocessing.

➡️ **Commit:** `git add -A && git commit -m "Fase 1: dati, EDA, baseline logistic regression"`

---

## Fase 2 — Modello & tracking

**2a**
> Integra MLflow. In `src/creditpulse/train.py` addestra un gradient boosting
> (HistGradientBoostingClassifier o LightGBM) con tuning iperparametri. Logga su MLflow:
> parametri, metriche (AUC, precision, recall, Brier score) e l'artifact della pipeline.
> Lancia 3-4 run con configurazioni diverse così il confronto giustifica il modello
> finale. Spiegami come avviare la MLflow UI in locale.

**2b**
> Aggiungi la calibrazione delle probabilità: confronta il modello non calibrato con
> Platt scaling e isotonic (CalibratedClassifierCV). Logga su MLflow il Brier score
> pre/post calibrazione. Salva il modello finale calibrato come artifact versionato in
> `models/`.

➡️ **Commit:** `git add -A && git commit -m "Fase 2: gradient boosting, MLflow, calibrazione"`

---

## Fase 3 — Soglia & spiegabilità

**3a**
> Implementa in `src/creditpulse/threshold.py` la scelta della soglia su MATRICE DI
> COSTO esplicita: un falso negativo (prestito a chi farà default) costa molto più di un
> falso positivo. Metti il rapporto costi in `config.py` (es. FN = 5x FP), calcola il
> costo atteso per ogni soglia e scegli quella che lo minimizza — non 0.5. Genera un
> reliability diagram e salvalo in `reports/`. Documenta perché quella soglia.

**3b**
> Integra SHAP in `src/creditpulse/explain.py`: una funzione che, data una singola
> istanza, restituisce i top-k fattori (feature + contributo) che hanno spinto lo score.
> Verifica su qualche esempio di test.

➡️ **Commit:** `git add -A && git commit -m "Fase 3: soglia su matrice di costo, SHAP"`

---

## Fase 4 — Serving

**4a**
> Definisci in `src/creditpulse/schemas.py` gli schema Pydantic di input/output con
> validazione dei range (età > 0, reddito ≥ 0, ecc.). Poi costruisci il servizio FastAPI
> in `src/creditpulse/api.py` con: POST /predict (profilo validato → probabilità default
> + classe secondo la soglia), POST /explain (top-k SHAP), GET /health (liveness),
> GET /model-info (versione + metriche chiave). L'artifact si carica UNA volta al boot.

**4b**
> Scrivi i test pytest in `tests/`: ogni endpoint (status code, forma risposta), input
> malformato rifiutato con 422, e un'invariante del modello (a parità di tutto, più
> debito → rischio non inferiore). Fai girare i test finché sono verdi.

➡️ **Commit:** `git add -A && git commit -m "Fase 4: FastAPI, schemi Pydantic, test"`

---

## Fase 5 — Container & CI

**5a**
> Crea un Dockerfile multi-stage (stage build per le dipendenze, immagine finale snella),
> e docker-compose.yml per lo sviluppo locale. Verifica che l'immagine builda e che
> /health risponda dentro il container. Tienila il più leggera possibile.

**5b**
> Crea `.github/workflows/ci.yml`: a ogni push esegue lint (ruff) + test pytest. Deve
> fallire se i test non passano.

➡️ **Commit:** `git add -A && git commit -m "Fase 5: Docker multi-stage, CI"`

---

## Fase 6 — Deploy & frontend

**6a**
> Crea `frontend/index.html` a pagina singola (HTML/JS vanilla): form con i campi del
> richiedente, chiama /predict e /explain, mostra score, classe di rischio e fattori SHAP
> in modo leggibile e ordinato. Servilo da FastAPI (file statico).

**6b** (deploy: lo faccio io manualmente sul mio account HF)
> Spiegami passo-passo come deployare questo servizio Docker su Hugging Face Spaces: cosa
> serve nel repo, la porta 7860 che HF si aspetta, come creare lo Space e cosa scrivere
> nel suo README. Adatta il Dockerfile se serve.

**6c**
> Aggiorna README.md finale: diagramma architettura, tutte le scelte di design motivate
> (gradient boosting vs baseline, soglia su matrice di costo, calibrazione), screenshot
> MLflow UI, link live allo Space, istruzioni per girare in locale. Questo README è ciò
> che legge il recruiter: curalo.

➡️ **Commit:** `git add -A && git commit -m "Fase 6: frontend, deploy, README finale"`

---

## Promemoria difesa in colloquio
Dopo ogni fase, chiedi a Claude Code: *"spiegami perché questa scelta e non l'alternativa"*.
Le 3 domande che l'intervistatore farà di sicuro:
- Perché questa soglia / come hai scelto il cut-off? → matrice di costo
- Come si comporta su query fuori distribuzione?
- Cosa cambieresti per portarlo davvero in produzione?

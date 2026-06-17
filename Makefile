# CreditPulse — comandi principali
.PHONY: install data eda baseline train mlflow-ui test lint api docker-build docker-up clean

install:        ## installa le dipendenze + package in editable mode
	pip install -r requirements.txt
	pip install -e .

data:           ## scarica il dataset (Fase 1)
	python scripts/download_data.py

eda:            ## esegue l'EDA (Fase 1)
	python notebooks/01_eda.py

baseline:       ## addestra la baseline logistic regression (Fase 1)
	python -m creditpulse.train_baseline

train:          ## addestra il modello + MLflow (Fase 2)
	python -m creditpulse.train

mlflow-ui:      ## apre la MLflow UI in locale (http://127.0.0.1:5000)
	python -m mlflow ui

test:           ## esegue i test
	pytest -q

lint:           ## lint con ruff
	ruff check .

api:            ## avvia il servizio FastAPI in locale
	uvicorn creditpulse.api:app --reload --port 7860

docker-build:   ## builda l'immagine Docker
	docker build -t creditpulse .

docker-up:      ## avvia con docker-compose
	docker compose up

clean:          ## rimuove cache e artifact locali
	rm -rf .pytest_cache .ruff_cache __pycache__ mlruns models/*.pkl reports/*.png

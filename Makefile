PYTHON = .venv/bin/python

.PHONY: all ingest kpis lifecycle segment abt train predict mlflow-ui

all: ingest lifecycle segment abt train predict

ingest:
	$(PYTHON) src/ingest.py

kpis:
	$(PYTHON) src/run_kpis.py

lifecycle:
	$(PYTHON) src/run_lifecycle.py

segment:
	$(PYTHON) src/segmentation.py

abt:
	$(PYTHON) src/build_abt.py

train:
	$(PYTHON) src/train.py

predict:
	$(PYTHON) src/predict.py

mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db

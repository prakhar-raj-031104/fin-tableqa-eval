# One command reproduces every number: `make all` (needs a running model endpoint, see README).
PY ?= python
CONFIG ?= configs/main.yaml

.PHONY: all data splits validate eval mcq report test lint smoke

all: data eval mcq report

data:
	$(PY) scripts/download_data.py

splits: data   # only needed if you change seed / subset sizes; the default id files are committed
	$(PY) scripts/make_splits.py --config $(CONFIG)

validate: data   # model-free checks of the data pipeline and retrieval
	$(PY) scripts/validate_data.py

eval:
	$(PY) scripts/run_eval.py --config $(CONFIG)

mcq:
	$(PY) scripts/run_mcq.py --config $(CONFIG)

report:
	$(PY) scripts/make_report.py --config $(CONFIG)

smoke: data    # 20 items per dataset + 20 MCQ items, one small model, separate run name
	$(PY) scripts/run_eval.py --config $(CONFIG) --run-name smoke --limit 20 --models qwen2.5-1.5b
	$(PY) scripts/run_mcq.py --config $(CONFIG) --run-name smoke --limit 20 --models qwen2.5-1.5b
	$(PY) scripts/make_report.py --config $(CONFIG) --run-name smoke --results-dir results/smoke --plots-dir results/smoke/plots --readme ''

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .
